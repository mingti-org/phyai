from __future__ import annotations

import json
import logging
import math
import os
import shutil
import time
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import BatchFeature

from enactive.training.sft.diagnostic_extensions import (
    _safe_float,
    _sanitize_metric_part,
    _tensor_stats,
    build_spike_diagnostic_summary,
    collect_ddp_rank_metrics,
    collect_extended_batch_metrics,
    collect_loss_component_metrics,
)


logger = logging.getLogger(__name__)

_PARAM_GROUPS: tuple[str, ...] = (
    "bridge",
    "discrete_action_classifier",
    "generator",
    "other",
    "understander",
    "visual_memory",
)
_PARAM_GROUP_INDEX: dict[str, int] = {group: idx for idx, group in enumerate(_PARAM_GROUPS)}


def _sharded_param_groups(model: torch.nn.Module) -> tuple[dict[int, tuple[Any, ...]], list[tuple[Any, ...]]]:
    """Identify sharded parameters and their sharding ProcessGroup tuples in deterministic order."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return {}, []
    if int(torch.distributed.get_world_size()) <= 1:
        return {}, []

    param_id_to_groups: dict[int, tuple[Any, ...]] = {}
    ordered_groups: list[tuple[Any, ...]] = []
    seen_group_keys: set[tuple[int, ...]] = set()

    def _register_groups(groups: tuple[Any, ...]) -> None:
        key = tuple(id(pg) for pg in groups)
        if key not in seen_group_keys:
            seen_group_keys.add(key)
            ordered_groups.append(groups)

    try:
        from torch.distributed.fsdp import FullyShardedDataParallel
    except ImportError:
        FullyShardedDataParallel = None

    if FullyShardedDataParallel is not None:
        for module in model.modules():
            if not isinstance(module, FullyShardedDataParallel):
                continue
            handles = getattr(module, "_handles", None)
            if handles is None:
                single_handle = getattr(module, "_handle", None)
                handles = (single_handle,) if single_handle is not None else ()
            for handle in handles:
                if handle is None or not getattr(handle, "uses_sharded_strategy", False):
                    continue
                pg = getattr(handle, "process_group", None) or getattr(module, "process_group", None)
                if pg is None or int(torch.distributed.get_world_size(pg)) <= 1:
                    continue
                group_tuple = (pg,)
                _register_groups(group_tuple)
                flat_param = getattr(handle, "flat_param", None)
                if flat_param is None:
                    continue
                if getattr(handle, "_use_orig_params", False):
                    for orig_param in getattr(flat_param, "_params", ()) or ():
                        param_id_to_groups[id(orig_param)] = group_tuple
                else:
                    param_id_to_groups[id(flat_param)] = group_tuple

    dtensor_cls = None
    shard_cls = None
    try:
        from torch.distributed.tensor import DTensor as _DTensor, Shard as _Shard

        dtensor_cls, shard_cls = _DTensor, _Shard
    except ImportError:
        try:
            from torch.distributed._tensor import DTensor as _DTensor, Shard as _Shard

            dtensor_cls, shard_cls = _DTensor, _Shard
        except ImportError:
            pass

    if dtensor_cls is not None and shard_cls is not None:
        for _, param in model.named_parameters():
            if not isinstance(param, dtensor_cls):
                continue
            mesh = getattr(param, "device_mesh", None)
            if mesh is None:
                continue
            shard_groups_list = []
            for dim, placement in enumerate(param.placements):
                if isinstance(placement, shard_cls):
                    pg = mesh.get_group(dim)
                    if pg is not None and int(torch.distributed.get_world_size(pg)) > 1:
                        shard_groups_list.append(pg)
            if shard_groups_list:
                group_tuple = tuple(shard_groups_list)
                _register_groups(group_tuple)
                param_id_to_groups[id(param)] = group_tuple

    return param_id_to_groups, ordered_groups


def _unwrap_local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    to_local = getattr(tensor, "to_local", None)
    if callable(to_local):
        try:
            if getattr(tensor, "placements", None) is not None and getattr(tensor, "device_mesh", None) is not None:
                return to_local()
        except Exception:
            pass
    return tensor

def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return int(default)
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return float(default)
    return float(value)


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None:
        return str(default)
    return str(value)


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, (dict, BatchFeature)):
        return value
    return {}


def understander_image_metadata(batch: dict[str, Any]) -> dict[str, Any]:
    """Describe retained raw images or the collator's consumed-image metadata."""
    images = batch.get("understander_images")
    if isinstance(images, torch.Tensor):
        return {"shape": list(images.shape), "dtype": str(images.dtype)}
    return batch.get("understander_image_metadata", {})


def _jsonable(value: Any, *, max_items: int = 256) -> Any:
    from enactive.core.common.json_utils import to_jsonable

    return to_jsonable(value, max_items=max_items, try_float=True, fallback="str")


class TrainingDiagnostics:
    """Low-frequency Enactive training diagnostics.

    The class only reads detached tensors and batch metadata. It does not change
    the forward loss, gradients, optimizer, or data fed into the model.
    """

    def __init__(self, config: Any, training_args: Any):
        self.enabled = _env_bool(
            "ENACTIVE_TRAIN_DIAGNOSTICS",
            bool(getattr(config, "train_diagnostics_enabled", False)),
        )
        self.interval = max(
            1,
            _env_int("ENACTIVE_TRAIN_DIAGNOSTICS_INTERVAL", int(getattr(config, "train_diagnostics_interval", 10))),
        )
        self.norm_interval = max(
            1,
            _env_int(
                "ENACTIVE_TRAIN_DIAGNOSTICS_NORM_INTERVAL",
                int(getattr(config, "train_diagnostics_norm_interval", 100)),
            ),
        )
        self.max_source_metrics = max(
            1,
            _env_int(
                "ENACTIVE_TRAIN_DIAGNOSTICS_MAX_SOURCE_METRICS",
                int(getattr(config, "train_diagnostics_max_source_metrics", 8)),
            ),
        )
        self.spike_dump = _env_bool(
            "ENACTIVE_TRAIN_DIAGNOSTICS_SPIKE_DUMP",
            bool(getattr(config, "train_diagnostics_spike_dump", True)),
        )
        self.spike_threshold = _env_float(
            "ENACTIVE_TRAIN_DIAGNOSTICS_SPIKE_THRESHOLD",
            float(getattr(config, "train_diagnostics_spike_threshold", 50.0)),
        )
        self.spike_mad_k = _env_float(
            "ENACTIVE_TRAIN_DIAGNOSTICS_SPIKE_MAD_K",
            float(getattr(config, "train_diagnostics_spike_mad_k", 6.0)),
        )
        self.clip_dump_threshold = _env_float(
            "ENACTIVE_TRAIN_DIAGNOSTICS_CLIP_DUMP_THRESHOLD",
            float(getattr(config, "train_diagnostics_clip_dump_threshold", 0.0)),
        )
        self.max_spike_dumps = max(
            0,
            _env_int(
                "ENACTIVE_TRAIN_DIAGNOSTICS_MAX_SPIKE_DUMPS",
                int(getattr(config, "train_diagnostics_max_spike_dumps", 50)),
            ),
        )
        self.dump_all_ranks = _env_bool(
            "ENACTIVE_TRAIN_DIAGNOSTICS_SPIKE_DUMP_ALL_RANKS",
            bool(getattr(config, "train_diagnostics_spike_dump_all_ranks", False)),
        )
        self.update_sample_tensors_per_group = max(
            0,
            _env_int(
                "ENACTIVE_TRAIN_DIAGNOSTICS_UPDATE_SAMPLE_TENSORS_PER_GROUP",
                int(getattr(config, "train_diagnostics_update_sample_tensors_per_group", 4)),
            ),
        )
        self.update_sample_elements = max(
            0,
            _env_int(
                "ENACTIVE_TRAIN_DIAGNOSTICS_UPDATE_SAMPLE_ELEMENTS",
                int(getattr(config, "train_diagnostics_update_sample_elements", 2048)),
            ),
        )
        self.log_mode = _env_str(
            "ENACTIVE_TRAIN_DIAGNOSTICS_LOG_MODE",
            str(getattr(config, "train_diagnostics_log_mode", "compact")),
        ).strip().lower()
        if self.log_mode not in {"minimal", "compact", "full", "none", "off"}:
            self.log_mode = "minimal"
        self.write_full_metrics = _env_bool(
            "ENACTIVE_TRAIN_DIAGNOSTICS_WRITE_FULL_METRICS",
            bool(getattr(config, "train_diagnostics_write_full_metrics", True)),
        )
        self.ddp_rank_metrics_enabled = _env_bool(
            "ENACTIVE_TRAIN_DIAGNOSTICS_DDP_RANK_METRICS",
            bool(getattr(config, "train_diagnostics_ddp_rank_metrics_enabled", True)),
        )
        self.layer_metrics_enabled = _env_bool(
            "ENACTIVE_TRAIN_DIAGNOSTICS_LAYER_METRICS",
            bool(getattr(config, "train_diagnostics_layer_metrics_enabled", False)),
        )
        self.layer_metrics_interval = max(
            1,
            _env_int(
                "ENACTIVE_TRAIN_DIAGNOSTICS_LAYER_INTERVAL",
                int(getattr(config, "train_diagnostics_layer_metrics_interval", 100)),
            ),
        )
        self.layer_metrics_max_modules = max(
            0,
            _env_int(
                "ENACTIVE_TRAIN_DIAGNOSTICS_LAYER_MAX_MODULES",
                int(getattr(config, "train_diagnostics_layer_metrics_max_modules", 64)),
            ),
        )
        self.layer_rank_max_dim = max(
            8,
            _env_int(
                "ENACTIVE_TRAIN_DIAGNOSTICS_LAYER_RANK_MAX_DIM",
                int(getattr(config, "train_diagnostics_layer_rank_max_dim", 256)),
            ),
        )
        self.layer_rank_max_params = max(
            0,
            _env_int(
                "ENACTIVE_TRAIN_DIAGNOSTICS_LAYER_RANK_MAX_PARAMS",
                int(getattr(config, "train_diagnostics_layer_rank_max_params", 32)),
            ),
        )
        self.grad_coverage_steps = max(
            0,
            _env_int(
                "ENACTIVE_TRAIN_DIAGNOSTICS_GRAD_COVERAGE_STEPS",
                int(getattr(config, "train_diagnostics_grad_coverage_steps", 3)),
            ),
        )
        self._grad_coverage_seen: set[str] = set()
        self._grad_coverage_hooks: list[Any] = []
        self._grad_coverage_registered = False

        output_root = getattr(config, "train_diagnostics_output_dir", None)
        if not output_root:
            output_root = Path(getattr(training_args, "output_dir", "output")) / "training_diagnostics"
        self.output_dir = Path(output_root)
        self._artifact_write_warned = False
        self.call_idx = 0
        self.loss_history: deque[float] = deque(maxlen=256)
        self.spike_dump_dirs: deque[Path] = deque()
        self.spike_steps: set[tuple[int, int]] = set()
        self.pending_batch_dumps: deque[dict[str, Any]] = deque(maxlen=32)
        self.param_snapshots: dict[tuple[str, str, tuple[int, ...]], torch.Tensor] = {}
        self.last_norm_step: int | None = None
        self._layer_hooks: list[Any] = []
        self._layer_hooks_model_id: int | None = None
        self._capture_layer_values = False
        self._layer_activation_stats: dict[str, dict[str, list[torch.Tensor]]] = defaultdict(
            lambda: {"input": [], "output": []}
        )
        self._layer_capture_step: int | None = None
        self._source_total_counts: Counter[str] = Counter()
        self._source_total_samples = 0
        self._load_existing_spike_dump_dirs()

    def prepare_layer_hooks(self, model: torch.nn.Module) -> None:
        """Install cheap, opt-in hooks for sampled Linear/Norm health signals.

        Hooks are inert except on diagnostic forwards. Values are detached and
        sampled before reduction so enabling the feature cannot retain graphs.
        """
        if not self.layer_metrics_enabled or self.layer_metrics_max_modules <= 0:
            return
        core = getattr(model, "module", model)
        if self._layer_hooks_model_id == id(core):
            return
        for handle in self._layer_hooks:
            try:
                handle.remove()
            except Exception:
                pass
        self._layer_hooks = []
        self._layer_hooks_model_id = id(core)
        selected = 0
        for name, module in core.named_modules():
            if selected >= self.layer_metrics_max_modules:
                break
            if not name:
                continue
            class_name = type(module).__name__.lower()
            is_norm = isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d)) or "rmsnorm" in class_name
            is_residual_envelope = any(token in name.lower() for token in ("residual", "transformer.layer", ".blocks."))
            if not isinstance(module, nn.Linear) and not is_norm and not is_residual_envelope:
                continue
            key = _sanitize_metric_part(name)
            self._layer_hooks.append(module.register_forward_hook(self._make_layer_hook(key)))
            selected += 1

    def _make_layer_hook(self, key: str):
        def _hook(module, inputs, output):
            if not self._capture_layer_values:
                return
            for label, value in (("input", inputs[0] if inputs else None), ("output", output)):
                tensor = self._first_tensor(value)
                if tensor is None or tensor.numel() == 0:
                    continue
                flat = tensor.detach().float().reshape(-1)
                max_items = min(int(flat.numel()), 4096)
                stride = max(1, int(flat.numel()) // max_items)
                self._layer_activation_stats[key][label].append(flat[::stride][:max_items])

        return _hook

    @staticmethod
    def _first_tensor(value: Any) -> torch.Tensor | None:
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, (list, tuple)):
            for item in value:
                found = TrainingDiagnostics._first_tensor(item)
                if found is not None:
                    return found
        if isinstance(value, dict):
            for item in value.values():
                found = TrainingDiagnostics._first_tensor(item)
                if found is not None:
                    return found
        return None

    def needs_layer_forward(self, step: int) -> bool:
        return (
            self.enabled
            and self.layer_metrics_enabled
            and self.layer_metrics_interval > 0
            and step != self._layer_capture_step
            and (step % self.layer_metrics_interval) == 0
            and ((self.call_idx + 1) % self.interval) == 0
        )

    def begin_forward_capture(self, global_step: int | None = None) -> None:
        """Capture activations on one forward per configured optimizer step."""
        step = int(self.call_idx if global_step is None else global_step)
        self._capture_layer_values = self.needs_layer_forward(step)
        if self._capture_layer_values:
            self._layer_capture_step = step
        self._layer_activation_stats.clear()

    def _layer_activation_metrics(self) -> dict[str, float]:
        metrics: dict[str, float] = {}
        aggregate_values: list[torch.Tensor] = []
        rank_ratios: list[float] = []
        aggregate_total = 0
        aggregate_nonfinite = 0
        for key, sides in self._layer_activation_stats.items():
            for side, values in sides.items():
                if not values:
                    continue
                flat = torch.cat(values)
                finite_mask = torch.isfinite(flat)
                aggregate_total += int(flat.numel())
                aggregate_nonfinite += int((~finite_mask).sum().item())
                metrics[f"diag/layer/{key}/{side}_nonfinite_frac"] = float((~finite_mask).float().mean().item())
                finite = flat[finite_mask]
                if finite.numel() == 0:
                    continue
                aggregate_values.append(finite)
                prefix = f"diag/layer/{key}/{side}"
                metrics[f"{prefix}_min"] = float(finite.min().item())
                metrics[f"{prefix}_max"] = float(finite.max().item())
                metrics[f"{prefix}_mean"] = float(finite.mean().item())
                metrics[f"{prefix}_abs_mean"] = float(finite.abs().mean().item())
                metrics[f"{prefix}_zero_frac"] = float((finite == 0).float().mean().item())
                if finite.numel() >= 16:
                    matrix = finite[: self.layer_rank_max_dim * self.layer_rank_max_dim]
                    width = min(self.layer_rank_max_dim, max(1, int(matrix.numel() ** 0.5)))
                    matrix = matrix[: (matrix.numel() // width) * width].reshape(-1, width)
                    if matrix.shape[0] > 1 and matrix.shape[1] > 1:
                        try:
                            rank = torch.linalg.matrix_rank(matrix).item()
                            metrics[f"{prefix}_rank"] = float(rank)
                            metrics[f"{prefix}_rank_ratio"] = float(rank) / min(matrix.shape)
                            rank_ratios.append(float(rank) / min(matrix.shape))
                        except Exception:
                            pass
        if aggregate_values:
            values = torch.cat(aggregate_values)
            metrics["diag/activation_stats/global_min"] = float(values.min().item())
            metrics["diag/activation_stats/global_max"] = float(values.max().item())
            metrics["diag/activation_stats/global_abs_mean"] = float(values.abs().mean().item())
            metrics["diag/activation_stats/global_zero_frac"] = float((values == 0).float().mean().item())
        if aggregate_total:
            metrics["diag/activation_stats/global_nonfinite_frac"] = aggregate_nonfinite / aggregate_total
        if rank_ratios:
            metrics["diag/activation_stats/min_rank_ratio"] = min(rank_ratios)
            metrics["diag/activation_stats/mean_rank_ratio"] = sum(rank_ratios) / len(rank_ratios)
        self._capture_layer_values = False
        return metrics

    def collect(
        self,
        *,
        model: torch.nn.Module,
        batch: dict[str, Any],
        output: dict[str, Any],
        losses: dict[str, Any],
        global_step: int,
        sync_gradients: bool,
        is_world_process_zero: bool,
        max_grad_norm: float | None = None,
    ) -> dict[str, float]:
        if not self.enabled:
            return {}

        self.call_idx += 1
        rank = self._rank()
        should_log_local = bool(is_world_process_zero)

        grad_coverage_missing: int | None = None
        if self.grad_coverage_steps and self.call_idx <= self.grad_coverage_steps:
            grad_coverage_missing = self._finalize_grad_coverage(
                model,
                final=(self.call_idx == self.grad_coverage_steps),
                log=should_log_local,
            )

        total_loss = _safe_float(losses.get("total_loss"))
        action_loss = _safe_float(losses.get("action_loss"))
        lm_loss = _safe_float(losses.get("lm_loss"))
        should_collect_detail = (self.call_idx % self.interval) == 0
        rank_metrics: dict[str, float] = {}
        if should_collect_detail and self.ddp_rank_metrics_enabled:
            rank_metrics.update(collect_ddp_rank_metrics(losses, output))

        detailed_metrics: dict[str, float] = {}
        if grad_coverage_missing is not None:
            detailed_metrics["diag/grad/uncovered_params"] = float(grad_coverage_missing)
        if should_log_local and should_collect_detail:
            detailed_metrics.update(self._batch_metrics(batch))
            detailed_metrics.update(self._flow_metrics(output, batch.get("sample_meta")))
            detailed_metrics.update(
                collect_extended_batch_metrics(
                    batch,
                    output,
                    max_source_metrics=self.max_source_metrics,
                )
            )
            detailed_metrics.update(collect_loss_component_metrics(losses))
            detailed_metrics.update(rank_metrics)
            if total_loss is not None:
                detailed_metrics["diag/loss/total_local"] = total_loss
            if action_loss is not None:
                detailed_metrics["diag/loss/action_local"] = action_loss
            if lm_loss is not None:
                detailed_metrics["diag/loss/lm_local"] = lm_loss
            if self.layer_metrics_enabled and self._capture_layer_values:
                detailed_metrics.update(self._layer_activation_metrics())

        if sync_gradients and self._should_collect_norms(int(global_step)):
            norm_metrics = self._module_norm_metrics(
                model,
                max_grad_norm=max_grad_norm,
                compute_local_only_details=should_log_local,
            )
            if should_log_local:
                detailed_metrics.update(norm_metrics)

        with self._best_effort_artifacts():
            should_dump_rank = should_log_local or self.dump_all_ranks
            if self.spike_dump and should_log_local and self.clip_dump_threshold > 0.0 and should_collect_detail:
                self._record_pending_batch_dump(
                    batch=batch,
                    output=output,
                    losses=losses,
                    global_step=int(global_step),
                    rank=rank,
                    trigger_metrics=detailed_metrics,
                )
            if self.spike_dump and should_dump_rank:
                self._maybe_dump_spike(
                    batch=batch,
                    output=output,
                    losses=losses,
                    total_loss=total_loss,
                    global_step=int(global_step),
                    rank=rank,
                    trigger_metrics=detailed_metrics,
                )
        if total_loss is not None and math.isfinite(total_loss):
            self.loss_history.append(total_loss)

        if not should_log_local:
            self._capture_layer_values = False
            return {}

        if detailed_metrics and self.write_full_metrics:
            with self._best_effort_artifacts():
                self._append_metrics_jsonl(
                    global_step=int(global_step),
                    rank=rank,
                    metrics=detailed_metrics,
                    losses=losses,
                )

        return self._metrics_for_log(detailed_metrics)

    def _metrics_for_log(self, metrics: dict[str, float]) -> dict[str, float]:
        if not metrics or self.log_mode in {"none", "off"}:
            return {}
        if self.log_mode == "full":
            return metrics
        if self.log_mode == "minimal":
            return self._minimal_metrics_for_log(metrics)

        exact = {
            "diag/data/action_mask_valid_ratio",
            "diag/data/action_target_rms_mean",
            "diag/data/action_target_rms_p95",
            "diag/data/target_path_xy_mean",
            "diag/data/target_path_xy_p95",
            "diag/data/target_lateral_ratio_mean",
            "diag/data/target_lateral_ratio_p95",
            "diag/data/target_max_abs_dyaw_mean",
            "diag/data/target_max_abs_dyaw_p95",
            "diag/data/lm_label_token_ratio",
            "diag/fm/loss_per_sample_mean",
            "diag/fm/loss_per_sample_p95",
            "diag/fm/loss_per_sample_max",
            "diag/fm/loss_rel",
            "diag/fm/loss_abs",
            "diag/fm/loss_abs_scaled",
            "diag/fm/abs_loss_scale",
            "diag/fm/abs_loss_effective_scale",
            "diag/fm/abs_loss_warmup_mult",
            "diag/fm/abs_loss_valid_ratio",
            "diag/fm/abs_loss_t_ge_min_ratio",
            "diag/fm/loss_generator_total",
            "diag/fm/loss_last_over_first",
            "diag/fm/loss_dim/dx",
            "diag/fm/loss_dim/dy",
            "diag/fm/loss_dim/dz",
            "diag/fm/loss_dim/dyaw",
            "diag/fm/t_mean",
            "diag/fm/t_p95",
            "diag/fm/target_velocity_norm_mean",
            "diag/fm/target_velocity_norm_p95",
            "diag/fm/pred_velocity_norm_mean",
            "diag/fm/pred_velocity_norm_p95",
            "diag/loss/total_local",
            "diag/loss/action_local",
            "diag/loss/lm_local",
            "diag/loss/action_weighted",
            "diag/loss/lm_weighted",
            "diag/loss/discrete_action_weighted",
            "diag/loss/objective_action_weight",
            "diag/grad_norm/preclip_global",
            "diag/param_norm/global",
            "diag/update_ratio_sample/global",
            "diag/grad_clip_active_est",
            "diag/grad_clip_scale_est",
            "diag/discrete_action/target_valid_frac",
            "diag/discrete_action/accuracy",
            "diag/discrete_action/balanced_accuracy",
            "diag/discrete_action/majority_baseline_accuracy",
            "diag/discrete_action/accuracy_minus_majority_baseline",
            "diag/discrete_action/worst_class_recall",
            "diag/discrete_action/macro_precision",
            "diag/discrete_action/target_entropy_norm",
            "diag/discrete_action/pred_entropy_mean",
        }
        prefixes = (
            "diag/source_frac/",
            "diag/source_cumulative_frac/",
            "diag/fm/loss_source/",
            "diag/context_mix/",
            "diag/context_loss/",
            "diag/source_context_count/",
            "diag/und_ar_mask/",
            "diag/data/trajectory_flags/",
            "diag/data/sample_identity/",
            "diag/ddp/",
            "diag/grad_norm/generator",
            "diag/grad_norm/understander",
            "diag/grad_norm/bridge",
            "diag/grad_norm/visual_memory",
            "diag/grad_norm/discrete_action_classifier",
            "diag/update_ratio_sample/generator",
            "diag/update_ratio_sample/understander",
            "diag/update_ratio_sample/bridge",
            "diag/update_ratio_sample/visual_memory",
            "diag/update_ratio_sample/discrete_action_classifier",
            "diag/grad_stats/",
            "diag/layer/",
            "diag/rank/",
        )
        return {k: v for k, v in metrics.items() if k in exact or k.startswith(prefixes)}

    def _minimal_metrics_for_log(self, metrics: dict[str, float]) -> dict[str, float]:
        exact = {
            "diag/grad/uncovered_params",
            "diag/data/target_lateral_ratio_p95",
            "diag/data/target_max_abs_dyaw_p95",
            "diag/fm/loss_per_sample_p95",
            "diag/fm/loss_per_sample_max",
            "diag/fm/loss_rel",
            "diag/fm/loss_abs",
            "diag/fm/loss_abs_scaled",
            "diag/fm/abs_loss_scale",
            "diag/fm/abs_loss_effective_scale",
            "diag/fm/abs_loss_warmup_mult",
            "diag/fm/loss_last_over_first",
            "diag/grad_clip_scale_est",
            "diag/update_ratio_sample/global",
            "diag/grad_stats/global_mean_abs",
            "diag/grad_stats/global_zero_frac",
            "diag/grad_stats/global_max_abs",
            "diag/grad_stats/global_min_abs",
            "diag/activation_stats/global_min",
            "diag/activation_stats/global_max",
            "diag/activation_stats/global_abs_mean",
            "diag/activation_stats/global_zero_frac",
            "diag/activation_stats/global_nonfinite_frac",
            "diag/activation_stats/min_rank_ratio",
            "diag/activation_stats/mean_rank_ratio",
        }
        prefixes = (
            "diag/source_frac/",
            "diag/source_cumulative_frac/",
            "diag/fm/loss_source/",
        )
        return {k: v for k, v in metrics.items() if k in exact or k.startswith(prefixes)}

    @contextmanager
    def _best_effort_artifacts(self):
        """Keep optional local diagnostics failures visible without interrupting ranks."""
        try:
            yield
        except Exception as exc:
            if not self._artifact_write_warned:
                logger.warning("Training diagnostics could not be recorded at %s: %s", self.output_dir, exc)
                self._artifact_write_warned = True

    def _append_metrics_jsonl(
        self, *, global_step: int, rank: int, metrics: dict[str, float], losses: dict[str, Any],
    ) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "global_step": int(global_step),
            "rank": int(rank),
            "losses": {k: _safe_float(v) for k, v in losses.items()},
            "metrics": metrics,
        }
        with (self.output_dir / f"metrics_rank{rank}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def record_trainer_metrics(
        self, *, logs: dict[str, Any], global_step: int, max_grad_norm: float,
        is_world_process_zero: bool,
    ) -> None:
        """Record post-step metrics and optional spike artifacts at one best-effort boundary."""
        if not self.enabled or not self.write_full_metrics or not is_world_process_zero:
            return
        grad_norm = logs.get("grad_norm")
        if grad_norm is None:
            return
        with self._best_effort_artifacts():
            grad_norm = float(grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm)
            metrics = {"diag/grad_norm/trainer_global": grad_norm}
            if max_grad_norm > 0.0:
                metrics["diag/grad_clip_active_est/trainer_global"] = float(grad_norm > max_grad_norm)
                metrics["diag/grad_clip_scale_est/trainer_global"] = min(
                    1.0, max_grad_norm / max(grad_norm, 1e-12),
                )
            learning_rate = logs.get("learning_rate")
            if learning_rate is not None:
                metrics["diag/optimizer/learning_rate"] = float(learning_rate)
            metrics = {key: value for key, value in metrics.items() if math.isfinite(value)}
            if not metrics:
                return
            if self.spike_dump and self.clip_dump_threshold > 0.0:
                self._maybe_dump_low_clip_runtime_batch(
                    global_step=int(global_step), rank=self._rank(), runtime_metrics=metrics,
                )
            self._append_metrics_jsonl(
                global_step=int(global_step), rank=self._rank(), metrics=metrics,
                losses={key: logs.get(key) for key in (
                    "loss", "total_loss", "action_loss", "lm_loss", "discrete_action_loss",
                )},
            )

    @staticmethod
    def _rank() -> int:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_rank())
        return int(os.environ.get("RANK", "0") or "0")

    def _should_collect_norms(self, global_step: int) -> bool:
        if self.last_norm_step == global_step:
            return False
        if global_step == 0 or (global_step % self.norm_interval) == 0:
            self.last_norm_step = global_step
            return True
        return False

    def prepare_grad_coverage_hooks(self, model: torch.nn.Module) -> None:
        """Register short-lived gradient hooks before the first backward pass.

        Reading ``param.grad`` after backward is unreliable with ZeRO/FSDP-style
        partitioning and some custom backward routes because gradients may be
        reduced, sharded, or cleared before diagnostics run. Hooks observe the
        local autograd edge when it fires, so this detects graph coverage without
        depending on when the backend stores ``param.grad``.
        """
        if not self.enabled or self.grad_coverage_steps <= 0 or self._grad_coverage_registered:
            return
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            try:
                handle = param.register_hook(self._make_grad_coverage_hook(name))
            except Exception:
                self._grad_coverage_seen.add(name)
                continue
            self._grad_coverage_hooks.append(handle)
        self._grad_coverage_registered = True

    def _make_grad_coverage_hook(self, name: str):
        def _hook(grad):
            try:
                if grad is None or bool(grad.detach().abs().max().item() > 0):
                    self._grad_coverage_seen.add(name)
            except Exception:
                self._grad_coverage_seen.add(name)
            return grad

        return _hook

    def _finalize_grad_coverage(self, model: torch.nn.Module, *, final: bool, log: bool) -> int | None:
        """前 N 步追踪从未触发非零梯度 hook 的 requires_grad 参数。"""
        if not final:
            return None
        all_trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        unseen = all_trainable.difference(self._grad_coverage_seen)
        for handle in self._grad_coverage_hooks:
            try:
                handle.remove()
            except Exception:
                pass
        self._grad_coverage_hooks = []
        if log:
            if unseen:
                sample = sorted(unseen)[:30]
                print(
                    f"[diag/grad-coverage] WARNING: {len(unseen)} requires_grad params "
                    f"received no nonzero grad in the first {self.grad_coverage_steps} steps "
                    f"(DDP/FSDP wiring or freeze-config suspect). Examples: {sample}",
                    flush=True,
                )
            else:
                print(
                    f"[diag/grad-coverage] all requires_grad params received gradients "
                    f"within the first {self.grad_coverage_steps} steps",
                    flush=True,
                )
        return len(unseen)

    def _batch_metrics(self, batch: dict[str, Any]) -> dict[str, float]:
        metrics: dict[str, float] = {}
        action_input = _as_mapping(batch.get("action_input"))
        action = action_input.get("action")
        action_mask = action_input.get("action_mask")
        if isinstance(action, torch.Tensor):
            action_f = action.detach().float()
            mask_f = (
                action_mask.detach().float()
                if isinstance(action_mask, torch.Tensor) and action_mask.shape == action.shape
                else torch.ones_like(action_f)
            )
            valid = mask_f > 0
            metrics["diag/data/action_mask_valid_ratio"] = float(valid.float().mean().item())
            denom_sample = mask_f.sum(dim=(1, 2)).clamp(min=1.0)
            sample_rms = ((action_f * mask_f).pow(2).sum(dim=(1, 2)) / denom_sample).sqrt()
            _tensor_stats("diag/data/action_target_rms", sample_rms, metrics)
            metrics["diag/data/action_abs_mean"] = float((action_f.abs() * mask_f).sum().item() / mask_f.sum().clamp(min=1).item())
            metrics["diag/data/action_horizon"] = float(action_f.shape[1]) if action_f.ndim >= 2 else 0.0
            metrics["diag/data/action_dim"] = float(action_f.shape[-1]) if action_f.ndim >= 1 else 0.0

            if action_f.ndim == 3 and action_f.shape[-1] >= 2:
                xy_mask = mask_f[..., :2]
                xy = action_f[..., :2] * xy_mask
                endpoint = xy.cumsum(dim=1)[:, -1, :]
                step_len = xy.pow(2).sum(dim=-1).sqrt()
                path_len = step_len.sum(dim=1)
                lateral_ratio = endpoint[:, 1].abs() / (endpoint[:, 0].abs() + 1e-6)
                _tensor_stats("diag/data/target_path_xy", path_len, metrics)
                _tensor_stats("diag/data/target_endpoint_x", endpoint[:, 0], metrics)
                _tensor_stats("diag/data/target_abs_endpoint_y", endpoint[:, 1].abs(), metrics)
                _tensor_stats("diag/data/target_lateral_ratio", lateral_ratio, metrics)
            if action_f.ndim == 3 and action_f.shape[-1] >= 4:
                yaw_mask = mask_f[..., 3]
                abs_yaw = action_f[..., 3].abs() * yaw_mask
                max_abs_yaw = abs_yaw.max(dim=1).values
                _tensor_stats("diag/data/target_abs_dyaw", abs_yaw[yaw_mask > 0], metrics)
                _tensor_stats("diag/data/target_max_abs_dyaw", max_abs_yaw, metrics)

        labels = batch.get("labels")
        if isinstance(labels, torch.Tensor):
            valid_labels = labels != -100
            metrics["diag/data/lm_label_tokens"] = float(valid_labels.sum().item())
            metrics["diag/data/lm_label_token_ratio"] = float(valid_labels.float().mean().item())

        attention_mask = batch.get("attention_mask")
        if isinstance(attention_mask, torch.Tensor):
            metrics["diag/data/input_tokens"] = float(attention_mask.detach().sum().item())
            metrics["diag/data/input_seq_len"] = float(attention_mask.shape[-1])

        for batch_key, metric_key in (
            ("batch_memory_budget_cost", "diag/data/batch_memory_budget/cost"),
            ("batch_memory_budget_original_cost", "diag/data/batch_memory_budget/original_cost"),
            ("batch_memory_budget_max_cost", "diag/data/batch_memory_budget/max_cost"),
            ("batch_memory_budget_input_tokens", "diag/data/batch_memory_budget/input_tokens"),
            ("batch_memory_budget_original_input_tokens", "diag/data/batch_memory_budget/original_input_tokens"),
            (
                "batch_memory_budget_max_padded_input_tokens",
                "diag/data/batch_memory_budget/max_padded_input_tokens",
            ),
            ("batch_memory_budget_original_batch_size", "diag/data/batch_memory_budget/original_batch_size"),
            ("batch_memory_budget_effective_batch_size", "diag/data/batch_memory_budget/effective_batch_size"),
            ("batch_memory_budget_dropped_action_samples", "diag/data/batch_memory_budget/dropped_action_samples"),
            ("batch_memory_budget_dropped_lm_only_samples", "diag/data/batch_memory_budget/dropped_lm_only_samples"),
        ):
            value = batch.get(batch_key)
            if isinstance(value, torch.Tensor) and value.numel() > 0:
                metrics[metric_key] = float(value.detach().reshape(-1)[0].cpu().item())
        dropped = batch.get("batch_memory_budget_dropped_indices")
        if isinstance(dropped, torch.Tensor):
            metrics["diag/data/batch_memory_budget/dropped_samples"] = float(dropped.numel())

        image_shape = understander_image_metadata(batch).get("shape", [])
        if len(image_shape) == 5:
            metrics["diag/data/understander_batch"] = float(image_shape[0])
            metrics["diag/data/understander_frames"] = float(image_shape[1])
            metrics["diag/data/understander_height"] = float(image_shape[-2])
            metrics["diag/data/understander_width"] = float(image_shape[-1])

        metas = batch.get("sample_meta") or []
        source_counts: dict[str, int] = defaultdict(int)
        for meta in metas:
            source_counts[self._source_name(meta)] += 1
        total = sum(source_counts.values())
        if total > 0:
            self._source_total_counts.update(source_counts)
            self._source_total_samples += total
            for source, count in sorted(source_counts.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_source_metrics]:
                key = _sanitize_metric_part(source)
                metrics[f"diag/source_count/{key}"] = float(count)
                metrics[f"diag/source_frac/{key}"] = float(count / total)
                metrics[f"diag/source_cumulative_frac/{key}"] = float(
                    self._source_total_counts[source] / max(1, self._source_total_samples)
                )

        return metrics

    def _flow_metrics(self, output: dict[str, Any], sample_meta: Any) -> dict[str, float]:
        metrics: dict[str, float] = {}
        loss_per_sample = output.get("fm_loss_per_sample")
        loss_per_horizon = output.get("fm_loss_per_horizon")
        loss_per_dim = output.get("fm_loss_per_dim")
        t = output.get("fm_t")
        target_norm = output.get("fm_target_velocity_norm_per_sample")
        pred_norm = output.get("fm_pred_velocity_norm_per_sample")

        for output_key, metric_key in (
            ("loss_rel", "diag/fm/loss_rel"),
            ("loss_rel_valid", "diag/fm/loss_rel_valid"),
            ("loss_rel_pad", "diag/fm/loss_rel_pad"),
            ("loss_abs", "diag/fm/loss_abs"),
            ("loss_abs_scaled", "diag/fm/loss_abs_scaled"),
            ("abs_loss_scale", "diag/fm/abs_loss_scale"),
            ("abs_loss_effective_scale", "diag/fm/abs_loss_effective_scale"),
            ("abs_loss_warmup_mult", "diag/fm/abs_loss_warmup_mult"),
            ("abs_loss_valid_ratio", "diag/fm/abs_loss_valid_ratio"),
            ("abs_loss_t_ge_min_ratio", "diag/fm/abs_loss_t_ge_min_ratio"),
            ("loss_generator_total", "diag/fm/loss_generator_total"),
        ):
            value = _safe_float(output.get(output_key))
            if value is not None:
                metrics[metric_key] = value

        if isinstance(loss_per_sample, torch.Tensor):
            lps = loss_per_sample.detach().float().reshape(-1)
            _tensor_stats("diag/fm/loss_per_sample", lps, metrics)
            metas = sample_meta or []
            by_source: dict[str, list[float]] = defaultdict(list)
            for idx, value in enumerate(lps.cpu().tolist()):
                meta = metas[idx] if idx < len(metas) else {}
                by_source[self._source_name(meta)].append(float(value))
            for source, values in sorted(by_source.items(), key=lambda kv: (-len(kv[1]), kv[0]))[: self.max_source_metrics]:
                key = _sanitize_metric_part(source)
                metrics[f"diag/fm/loss_source/{key}"] = float(sum(values) / max(1, len(values)))
                metrics[f"diag/fm/loss_source_count/{key}"] = float(len(values))

        if isinstance(loss_per_horizon, torch.Tensor):
            h = loss_per_horizon.detach().float().reshape(-1)
            for idx, value in enumerate(h.cpu().tolist()):
                metrics[f"diag/fm/loss_h{idx:02d}"] = float(value)
            if h.numel() > 1:
                metrics["diag/fm/loss_last_over_first"] = float(h[-1].item() / max(float(h[0].item()), 1e-8))

        if isinstance(loss_per_dim, torch.Tensor):
            d = loss_per_dim.detach().float().reshape(-1)
            dim_names = ["dx", "dy", "dz", "dyaw"]
            for idx, value in enumerate(d.cpu().tolist()):
                dim_name = dim_names[idx] if idx < len(dim_names) else f"d{idx:02d}"
                metrics[f"diag/fm/loss_dim/{dim_name}"] = float(value)

        if isinstance(t, torch.Tensor):
            t_flat = t.detach().float().reshape(-1)
            _tensor_stats("diag/fm/t", t_flat, metrics)
            if isinstance(loss_per_sample, torch.Tensor):
                lps = loss_per_sample.detach().float().reshape(-1)
                n = min(t_flat.numel(), lps.numel())
                t_flat = t_flat[:n]
                lps = lps[:n]
                for i in range(5):
                    lo = i / 5.0
                    hi = (i + 1) / 5.0
                    if i == 4:
                        mask = (t_flat >= lo) & (t_flat <= hi)
                    else:
                        mask = (t_flat >= lo) & (t_flat < hi)
                    if mask.any():
                        metrics[f"diag/fm/loss_tbin_{int(lo * 100):02d}_{int(hi * 100):02d}"] = float(lps[mask].mean().item())
                        metrics[f"diag/fm/count_tbin_{int(lo * 100):02d}_{int(hi * 100):02d}"] = float(mask.sum().item())

        if isinstance(target_norm, torch.Tensor):
            _tensor_stats("diag/fm/target_velocity_norm", target_norm, metrics)
        if isinstance(pred_norm, torch.Tensor):
            _tensor_stats("diag/fm/pred_velocity_norm", pred_norm, metrics)

        return metrics

    @staticmethod
    def _source_name(meta: Any) -> str:
        if not isinstance(meta, dict):
            return "unknown"
        for key in ("source", "dataset_name", "dataset", "path", "dataset_path"):
            value = meta.get(key)
            if value:
                return str(value)
        return "unknown"

    def _module_norm_metrics(
        self,
        model: torch.nn.Module,
        *,
        max_grad_norm: float | None,
        compute_local_only_details: bool = True,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {}
        sharded_param_groups, ordered_shard_groups = _sharded_param_groups(model)
        if not compute_local_only_details and not ordered_shard_groups:
            return metrics

        group_grad_sq: dict[str, float] = defaultdict(float)
        group_param_sq: dict[str, float] = defaultdict(float)
        group_update_sq: dict[str, float] = defaultdict(float)
        group_update_ref_sq: dict[str, float] = defaultdict(float)
        group_param_tensors: dict[str, int] = defaultdict(int)
        group_grad_tensors: dict[str, int] = defaultdict(int)
        group_grad_abs_sum: dict[str, float] = defaultdict(float)
        group_grad_values: dict[str, int] = defaultdict(int)
        group_grad_zero_values: dict[str, int] = defaultdict(int)
        group_grad_max: dict[str, float] = defaultdict(float)
        group_grad_min: dict[str, float] = {}
        group_sampled_tensors: dict[str, int] = defaultdict(int)
        ranked_params = 0
        new_snapshots: dict[tuple[str, str, tuple[int, ...]], torch.Tensor] = {}

        num_groups = len(_PARAM_GROUPS)
        shard_buckets: dict[tuple[int, ...], tuple[list[list[float]], list[float], list[float]]] = {
            tuple(id(pg) for pg in group_tuple): (
                [[0.0] * 7 for _ in range(num_groups)],
                [0.0] * num_groups,
                [float("inf")] * num_groups,
            )
            for group_tuple in ordered_shard_groups
        }

        with torch.no_grad():
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                shard_groups = sharded_param_groups.get(id(param))
                if not compute_local_only_details and not shard_groups:
                    continue
                local_param = _unwrap_local_tensor(param.detach())
                if local_param.numel() == 0:
                    continue
                group = self._param_group(name)
                group_idx = _PARAM_GROUP_INDEX[group]

                param_sq_val = 0.0
                try:
                    p_norm = local_param.float().norm(2)
                    param_sq_val = float(p_norm.item()) ** 2
                except Exception:
                    pass

                grad = param.grad
                has_grad = grad is not None
                grad_sq_val = 0.0
                grad_abs_val = 0.0
                grad_val_count = 0
                grad_zero_count = 0
                grad_max_val = 0.0
                grad_min_val = float("inf")
                if grad is not None:
                    local_grad = _unwrap_local_tensor(grad.detach())
                    if local_grad.numel() > 0:
                        try:
                            grad_f = local_grad.float()
                            g_norm = grad_f.norm(2)
                            grad_sq_val = float(g_norm.item()) ** 2
                            sampled_grad = grad_f.reshape(-1)
                            if sampled_grad.numel() > 4096:
                                stride = max(1, sampled_grad.numel() // 4096)
                                sampled_grad = sampled_grad[::stride][:4096]
                            finite_grad = sampled_grad[torch.isfinite(sampled_grad)]
                            if finite_grad.numel():
                                grad_abs_val = float(finite_grad.abs().sum().item())
                                grad_val_count = int(finite_grad.numel())
                                grad_zero_count = int((finite_grad == 0).sum().item())
                                grad_max_val = float(finite_grad.abs().max().item())
                                grad_min_val = float(finite_grad.abs().min().item())
                        except Exception:
                            pass

                if shard_groups:
                    bucket_key = tuple(id(pg) for pg in shard_groups)
                    sum_rows, max_vals, min_vals = shard_buckets[bucket_key]
                    row = sum_rows[group_idx]
                    row[0] += grad_sq_val
                    row[1] += param_sq_val
                    row[2] += grad_abs_val
                    row[3] += float(grad_val_count)
                    row[4] += float(grad_zero_count)
                    row[5] += 1.0 if has_grad else 0.0
                    row[6] += 1.0
                    if grad_max_val > max_vals[group_idx]:
                        max_vals[group_idx] = grad_max_val
                    if grad_min_val < min_vals[group_idx]:
                        min_vals[group_idx] = grad_min_val
                else:
                    group_param_tensors[group] += 1
                    group_param_sq[group] += param_sq_val
                    if has_grad:
                        group_grad_tensors[group] += 1
                        group_grad_sq[group] += grad_sq_val
                        if grad_val_count:
                            group_grad_abs_sum[group] += grad_abs_val
                            group_grad_values[group] += grad_val_count
                            group_grad_zero_values[group] += grad_zero_count
                            group_grad_max[group] = max(group_grad_max[group], grad_max_val)
                            group_grad_min[group] = min(group_grad_min.get(group, float("inf")), grad_min_val)

                if not compute_local_only_details:
                    continue

                if (
                    self.layer_metrics_enabled
                    and self.layer_rank_max_params > 0
                    and ranked_params < self.layer_rank_max_params
                    and local_param.ndim == 2
                    and min(local_param.shape) > 1
                ):
                    try:
                        matrix = local_param.float()
                        row_step = max(1, matrix.shape[0] // self.layer_rank_max_dim)
                        col_step = max(1, matrix.shape[1] // self.layer_rank_max_dim)
                        matrix = matrix[::row_step, ::col_step][: self.layer_rank_max_dim, : self.layer_rank_max_dim]
                        if matrix.shape[0] > 1 and matrix.shape[1] > 1:
                            rank = float(torch.linalg.matrix_rank(matrix).item())
                            key = _sanitize_metric_part(name)
                            metrics[f"diag/rank/param/{key}"] = rank
                            metrics[f"diag/rank/param/{key}_ratio"] = rank / min(matrix.shape)
                            ranked_params += 1
                    except Exception:
                        pass
                if (
                    self.update_sample_tensors_per_group > 0
                    and self.update_sample_elements > 0
                    and group_sampled_tensors[group] < self.update_sample_tensors_per_group
                ):
                    sample = self._sample_param(local_param)
                    if sample is not None:
                        snap_key = (group, name, tuple(local_param.shape))
                        prev = self.param_snapshots.get(snap_key)
                        if prev is not None and prev.shape == sample.shape:
                            diff = sample - prev
                            group_update_sq[group] += float(diff.float().pow(2).sum().item())
                            group_update_ref_sq[group] += float(prev.float().pow(2).sum().item())
                        new_snapshots[snap_key] = sample
                        group_sampled_tensors[group] += 1

        for group_tuple in ordered_shard_groups:
            bucket_key = tuple(id(pg) for pg in group_tuple)
            sum_rows, max_vals, min_vals = shard_buckets[bucket_key]
            backend_name = ""
            try:
                backend_name = str(torch.distributed.get_backend(group_tuple[0])).lower()
            except Exception:
                pass
            reduce_device = (
                torch.device("cuda", torch.cuda.current_device())
                if "nccl" in backend_name and torch.cuda.is_available()
                else torch.device("cpu")
            )
            sum_buf = torch.tensor(sum_rows, device=reduce_device, dtype=torch.float64)
            max_buf = torch.tensor(max_vals, device=reduce_device, dtype=torch.float64)
            min_buf = torch.tensor(min_vals, device=reduce_device, dtype=torch.float64)
            for pg in group_tuple:
                torch.distributed.all_reduce(sum_buf, op=torch.distributed.ReduceOp.SUM, group=pg)
                torch.distributed.all_reduce(max_buf, op=torch.distributed.ReduceOp.MAX, group=pg)
                torch.distributed.all_reduce(min_buf, op=torch.distributed.ReduceOp.MIN, group=pg)

            if compute_local_only_details:
                reduced_sums = sum_buf.cpu().tolist()
                reduced_maxs = max_buf.cpu().tolist()
                reduced_mins = min_buf.cpu().tolist()
                for group_idx, group in enumerate(_PARAM_GROUPS):
                    r_sum = reduced_sums[group_idx]
                    r_param_tensors = int(round(r_sum[6]))
                    if r_param_tensors <= 0:
                        continue
                    group_grad_sq[group] += float(r_sum[0])
                    group_param_sq[group] += float(r_sum[1])
                    group_grad_abs_sum[group] += float(r_sum[2])
                    r_grad_values = int(round(r_sum[3]))
                    group_grad_values[group] += r_grad_values
                    group_grad_zero_values[group] += int(round(r_sum[4]))
                    group_grad_tensors[group] += int(round(r_sum[5]))
                    group_param_tensors[group] += r_param_tensors
                    if r_grad_values > 0:
                        group_grad_max[group] = max(group_grad_max[group], float(reduced_maxs[group_idx]))
                        r_min = float(reduced_mins[group_idx])
                        if math.isfinite(r_min):
                            group_grad_min[group] = min(group_grad_min.get(group, float("inf")), r_min)

        if not compute_local_only_details:
            return metrics

        if new_snapshots:
            self.param_snapshots = new_snapshots

        global_grad_sq = sum(group_grad_sq.values())
        global_param_sq = sum(group_param_sq.values())
        global_update_sq = sum(group_update_sq.values())
        global_update_ref_sq = sum(group_update_ref_sq.values())
        metrics["diag/grad_norm/preclip_global"] = math.sqrt(max(global_grad_sq, 0.0))
        metrics["diag/param_norm/global"] = math.sqrt(max(global_param_sq, 0.0))
        if global_update_ref_sq > 0:
            metrics["diag/update_norm_sample/global"] = math.sqrt(max(global_update_sq, 0.0))
            metrics["diag/update_ratio_sample/global"] = math.sqrt(max(global_update_sq, 0.0)) / max(
                math.sqrt(global_update_ref_sq),
                1e-12,
            )
        if max_grad_norm is not None and max_grad_norm > 0:
            grad_norm = metrics["diag/grad_norm/preclip_global"]
            metrics["diag/grad_clip_active_est"] = 1.0 if grad_norm > float(max_grad_norm) else 0.0
            metrics["diag/grad_clip_scale_est"] = min(1.0, float(max_grad_norm) / max(grad_norm, 1e-12))

        total_grad_values = sum(group_grad_values.values())
        if total_grad_values:
            metrics["diag/grad_stats/global_mean_abs"] = sum(group_grad_abs_sum.values()) / total_grad_values
            metrics["diag/grad_stats/global_zero_frac"] = sum(group_grad_zero_values.values()) / total_grad_values
            metrics["diag/grad_stats/global_max_abs"] = max(group_grad_max.values(), default=0.0)
            finite_mins = [value for value in group_grad_min.values() if math.isfinite(value)]
            metrics["diag/grad_stats/global_min_abs"] = min(finite_mins, default=0.0)

        for group in sorted(group_param_tensors):
            safe_group = _sanitize_metric_part(group)
            p_norm = math.sqrt(max(group_param_sq.get(group, 0.0), 0.0))
            g_norm = math.sqrt(max(group_grad_sq.get(group, 0.0), 0.0))
            metrics[f"diag/param_norm/{safe_group}"] = p_norm
            metrics[f"diag/grad_norm/{safe_group}"] = g_norm
            metrics[f"diag/grad_present_frac/{safe_group}"] = float(group_grad_tensors.get(group, 0)) / max(
                1,
                group_param_tensors[group],
            )
            count = group_grad_values.get(group, 0)
            if count:
                metrics[f"diag/grad_stats/{safe_group}/mean_abs"] = group_grad_abs_sum[group] / count
                metrics[f"diag/grad_stats/{safe_group}/zero_frac"] = group_grad_zero_values[group] / count
                metrics[f"diag/grad_stats/{safe_group}/max_abs"] = group_grad_max[group]
                min_val = group_grad_min.get(group, float("inf"))
                metrics[f"diag/grad_stats/{safe_group}/min_abs"] = min_val if math.isfinite(min_val) else 0.0
            if group_update_ref_sq.get(group, 0.0) > 0:
                u_norm = math.sqrt(max(group_update_sq.get(group, 0.0), 0.0))
                metrics[f"diag/update_norm_sample/{safe_group}"] = u_norm
                metrics[f"diag/update_ratio_sample/{safe_group}"] = u_norm / max(
                    math.sqrt(group_update_ref_sq[group]),
                    1e-12,
                )
        return metrics

    @staticmethod
    def _param_group(name: str) -> str:
        clean = name.removeprefix("module.")
        if "visual_memory" in clean or ".temporal_" in clean or "geometry_memory" in clean:
            return "visual_memory"
        if "discrete_action_classifier" in clean:
            return "discrete_action_classifier"
        if "generator" in clean:
            return "generator"
        if "flow_model" in clean:
            return "generator"
        if "bridge" in clean or "qformer" in clean:
            return "bridge"
        if clean.startswith("understander.") or ".understander." in clean:
            return "understander"
        return "other"

    def _sample_param(self, param: torch.nn.Parameter) -> torch.Tensor | None:
        try:
            flat = param.detach().reshape(-1)
            if flat.numel() == 0:
                return None
            if flat.numel() <= self.update_sample_elements:
                return flat.float().cpu().clone()
            step = max(1, flat.numel() // self.update_sample_elements)
            return flat[::step][: self.update_sample_elements].float().cpu().clone()
        except Exception:
            return None

    def _maybe_dump_spike(
        self,
        *,
        batch: dict[str, Any],
        output: dict[str, Any],
        losses: dict[str, Any],
        total_loss: float | None,
        global_step: int,
        rank: int,
        trigger_metrics: dict[str, float] | None = None,
    ) -> None:
        if total_loss is None or self.max_spike_dumps <= 0:
            return
        key = (rank, global_step)
        if key in self.spike_steps:
            return

        reasons = []
        if not math.isfinite(total_loss):
            reasons.append("non_finite_total_loss")
        if self.spike_threshold > 0 and total_loss >= self.spike_threshold:
            reasons.append(f"total_loss>={self.spike_threshold:g}")
        if len(self.loss_history) >= 20 and math.isfinite(total_loss):
            hist = sorted(v for v in self.loss_history if math.isfinite(v))
            if hist:
                median = hist[len(hist) // 2]
                deviations = sorted(abs(v - median) for v in hist)
                mad = deviations[len(deviations) // 2] if deviations else 0.0
                floor = max(mad, 1e-6)
                if total_loss > median + self.spike_mad_k * floor:
                    reasons.append(f"total_loss>median+{self.spike_mad_k:g}*MAD")
        trigger_metrics = trigger_metrics or {}
        if self.clip_dump_threshold > 0.0:
            for metric_key in (
                "diag/grad_clip_scale_est/trainer_global",
                "diag/grad_clip_scale_est",
            ):
                clip_scale = _safe_float(trigger_metrics.get(metric_key))
                if clip_scale is not None and 0.0 <= clip_scale <= self.clip_dump_threshold:
                    reasons.append(f"{metric_key}<={self.clip_dump_threshold:g}")
                    break
        if not reasons:
            return

        self.spike_steps.add(key)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        dump_dir = self.output_dir / "spikes" / f"step_{global_step:08d}_rank_{rank}_{stamp}"
        self._reserve_spike_dump_slot(dump_dir)
        dump_dir.mkdir(parents=True, exist_ok=True)
        self.spike_dump_dirs.append(dump_dir)

        metrics = {
            "global_step": global_step,
            "rank": rank,
            "reasons": reasons,
            "losses": {k: _safe_float(v) for k, v in losses.items()},
        }
        metrics["diagnostic_metrics"] = {
            **collect_loss_component_metrics(losses),
            **collect_extended_batch_metrics(
                batch,
                output,
                max_source_metrics=self.max_source_metrics,
            ),
            **{
                str(k): float(v)
                for k, v in trigger_metrics.items()
                if isinstance(v, (int, float)) and math.isfinite(float(v))
            },
        }
        self._write_json(dump_dir / "metrics.json", metrics)
        self._write_json(dump_dir / "sample_meta.json", _jsonable(batch.get("sample_meta") or []))
        self._write_json(dump_dir / "batch_summary.json", _jsonable(self._batch_dump_summary(batch, output)))
        self._write_trajectory_dump(dump_dir, batch, output)

    def _record_pending_batch_dump(
        self,
        *,
        batch: dict[str, Any],
        output: dict[str, Any],
        losses: dict[str, Any],
        global_step: int,
        rank: int,
        trigger_metrics: dict[str, float],
    ) -> None:
        try:
            self.pending_batch_dumps.append(
                {
                    "global_step": int(global_step),
                    "rank": int(rank),
                    "losses": {k: _safe_float(v) for k, v in losses.items()},
                    "diagnostic_metrics": {
                        str(k): float(v)
                        for k, v in trigger_metrics.items()
                        if isinstance(v, (int, float)) and math.isfinite(float(v))
                    },
                    "sample_meta": _jsonable(batch.get("sample_meta") or []),
                    "batch_summary": _jsonable(self._batch_dump_summary(batch, output)),
                    "top_trajectories": self._trajectory_dump_records(batch, output),
                }
            )
        except Exception:
            return

    def _maybe_dump_low_clip_runtime_batch(
        self,
        *,
        global_step: int,
        rank: int,
        runtime_metrics: dict[str, float],
    ) -> None:
        if self.max_spike_dumps <= 0:
            return
        for metric_key in (
            "diag/grad_clip_scale_est/trainer_global",
            "diag/grad_clip_scale_est",
        ):
            clip_scale = _safe_float(runtime_metrics.get(metric_key))
            if clip_scale is None or not (0.0 <= clip_scale <= self.clip_dump_threshold):
                continue
            snapshot = self._select_pending_batch_dump(global_step)
            if snapshot is None:
                return
            self._write_pending_batch_dump(
                snapshot,
                global_step=global_step,
                rank=rank,
                reasons=[f"{metric_key}<={self.clip_dump_threshold:g}"],
                runtime_metrics=runtime_metrics,
            )
            return

    def _select_pending_batch_dump(self, global_step: int) -> dict[str, Any] | None:
        if not self.pending_batch_dumps:
            return None
        candidates = [item for item in self.pending_batch_dumps if int(item.get("global_step", -1)) <= int(global_step)]
        if candidates:
            return max(candidates, key=lambda item: int(item.get("global_step", -1)))
        return self.pending_batch_dumps[-1]

    def _write_pending_batch_dump(
        self,
        snapshot: dict[str, Any],
        *,
        global_step: int,
        rank: int,
        reasons: list[str],
        runtime_metrics: dict[str, float],
    ) -> None:
        key = (int(rank), int(global_step))
        if key in self.spike_steps:
            return
        self.spike_steps.add(key)

        stamp = time.strftime("%Y%m%d_%H%M%S")
        dump_dir = self.output_dir / "spikes" / f"step_{global_step:08d}_rank_{rank}_{stamp}"
        self._reserve_spike_dump_slot(dump_dir)
        dump_dir.mkdir(parents=True, exist_ok=True)
        self.spike_dump_dirs.append(dump_dir)

        diagnostic_metrics = dict(snapshot.get("diagnostic_metrics") or {})
        diagnostic_metrics.update(
            {
                str(k): float(v)
                for k, v in runtime_metrics.items()
                if isinstance(v, (int, float)) and math.isfinite(float(v))
            }
        )
        metrics = {
            "global_step": int(global_step),
            "batch_global_step": int(snapshot.get("global_step", global_step)),
            "rank": int(rank),
            "reasons": list(reasons),
            "losses": snapshot.get("losses") or {},
            "diagnostic_metrics": diagnostic_metrics,
        }
        self._write_json(dump_dir / "metrics.json", metrics)
        self._write_json(dump_dir / "sample_meta.json", snapshot.get("sample_meta") or [])
        self._write_json(dump_dir / "batch_summary.json", snapshot.get("batch_summary") or {})
        self._write_trajectory_records(dump_dir, snapshot.get("top_trajectories") or [])

    def _load_existing_spike_dump_dirs(self) -> None:
        if self.max_spike_dumps <= 0:
            return
        spikes_root = self.output_dir / "spikes"
        dirs_with_mtime: list[tuple[float, str, Path]] = []
        try:
            candidates = list(spikes_root.glob("step_*"))
        except Exception:
            return
        for path in candidates:
            try:
                if not path.is_dir():
                    continue
                dirs_with_mtime.append((path.stat().st_mtime, path.name, path))
            except FileNotFoundError:
                continue
            except Exception:
                continue
        dirs_with_mtime.sort(key=lambda item: (item[0], item[1]))
        self.spike_dump_dirs.clear()
        for _, _, path in dirs_with_mtime:
            self.spike_dump_dirs.append(path)
        if self._rank() != 0:
            return
        while len(self.spike_dump_dirs) > self.max_spike_dumps:
            old_dir = self.spike_dump_dirs.popleft()
            try:
                shutil.rmtree(old_dir)
            except FileNotFoundError:
                pass
            except Exception:
                pass

    def _reserve_spike_dump_slot(self, new_dump_dir: Path) -> None:
        if self.max_spike_dumps <= 0:
            return
        while len(self.spike_dump_dirs) >= self.max_spike_dumps:
            old_dir = self.spike_dump_dirs.popleft()
            if old_dir == new_dump_dir:
                continue
            try:
                shutil.rmtree(old_dir)
            except FileNotFoundError:
                pass
            except Exception:
                pass

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _batch_dump_summary(self, batch: dict[str, Any], output: dict[str, Any]) -> dict[str, Any]:
        action_input = _as_mapping(batch.get("action_input"))
        result: dict[str, Any] = {}
        for key in ("action", "action_mask", "state"):
            value = action_input.get(key)
            if isinstance(value, torch.Tensor):
                result[f"action_input.{key}"] = {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "min": _safe_float(value.detach().float().min()) if value.numel() else None,
                    "max": _safe_float(value.detach().float().max()) if value.numel() else None,
                    "mean": _safe_float(value.detach().float().mean()) if value.numel() else None,
                }
        for key in ("input_ids", "attention_mask", "labels"):
            value = batch.get(key)
            if isinstance(value, torch.Tensor):
                result[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
        image_metadata = understander_image_metadata(batch)
        if image_metadata:
            result["understander_images"] = image_metadata
        for key in (
            "context_sub_mode",
            "context_has_cot",
            "context_has_summary",
            "context_has_future_tokens",
            "context_future_token_count",
            "context_lm_label_enabled",
            "und_ar_mask",
        ):
            value = batch.get(key)
            if isinstance(value, torch.Tensor):
                result[key] = _jsonable(value, max_items=256)
        for key in (
            "loss_rel",
            "loss_rel_valid",
            "loss_rel_pad",
            "loss_abs",
            "loss_abs_scaled",
            "abs_loss_scale",
            "abs_loss_effective_scale",
            "abs_loss_warmup_mult",
            "abs_loss_valid_ratio",
            "abs_loss_t_ge_min_ratio",
            "loss_generator_total",
            "fm_loss_per_sample",
            "fm_loss_abs_per_sample",
            "fm_loss_abs_scaled_per_sample",
            "fm_loss_per_horizon",
            "fm_loss_per_dim",
            "fm_t",
            "fm_target_velocity_norm_per_sample",
            "fm_pred_velocity_norm_per_sample",
            "discrete_action_logits",
            "discrete_action_pred",
        ):
            value = output.get(key)
            if isinstance(value, torch.Tensor):
                result[key] = _jsonable(value, max_items=128)
        result["spike_diagnostics"] = build_spike_diagnostic_summary(
            batch,
            output,
            max_source_metrics=self.max_source_metrics,
        )
        return result

    def _write_trajectory_dump(self, dump_dir: Path, batch: dict[str, Any], output: dict[str, Any]) -> None:
        self._write_trajectory_records(dump_dir, self._trajectory_dump_records(batch, output))

    def _trajectory_dump_records(self, batch: dict[str, Any], output: dict[str, Any]) -> list[dict[str, Any]]:
        action_input = _as_mapping(batch.get("action_input"))
        action = action_input.get("action")
        if not isinstance(action, torch.Tensor) or action.ndim != 3:
            return []
        loss_per_sample = output.get("fm_loss_per_sample")
        if isinstance(loss_per_sample, torch.Tensor) and loss_per_sample.numel() == action.shape[0]:
            top = torch.topk(loss_per_sample.detach().float().cpu(), k=min(8, action.shape[0])).indices.tolist()
        else:
            top = list(range(min(8, action.shape[0])))
        metas = batch.get("sample_meta") or []
        action_cpu = action.detach().float().cpu()
        records = []
        for idx in top:
            records.append(
                {
                    "batch_index": int(idx),
                    "sample_meta": _jsonable(metas[idx]) if idx < len(metas) else {},
                    "action_xyzyaw": action_cpu[idx, :, : min(4, action_cpu.shape[-1])].tolist(),
                }
            )
        return records

    def _write_trajectory_records(self, dump_dir: Path, records: list[dict[str, Any]]) -> None:
        self._write_json(dump_dir / "top_trajectories.json", records)

        if not records:
            return
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(6, 6))
            for record in records:
                idx = int(record.get("batch_index", 0))
                action_arr = torch.as_tensor(record.get("action_xyzyaw") or [], dtype=torch.float32)
                if action_arr.ndim != 2 or action_arr.shape[-1] < 2:
                    continue
                xy = action_arr[:, :2].cumsum(dim=0)
                source = self._source_name(record.get("sample_meta"))
                label = f"{idx}:{_sanitize_metric_part(source, max_len=24)}"
                ax.plot(xy[:, 0].numpy(), xy[:, 1].numpy(), marker="o", markersize=2, linewidth=1, label=label)
                ax.scatter([xy[-1, 0].item()], [xy[-1, 1].item()], s=18)
            ax.axhline(0.0, color="0.85", linewidth=0.8)
            ax.axvline(0.0, color="0.85", linewidth=0.8)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("cumsum action x")
            ax.set_ylabel("cumsum action y")
            ax.legend(fontsize=7, loc="best")
            fig.tight_layout()
            fig.savefig(dump_dir / "top_trajectories.png", dpi=160)
            plt.close(fig)
        except Exception:
            return
