from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import Any

import torch

from enactive.core.prompt.context_mix import CONTEXT_MODE_NAMES, get_context_mode_spec


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _safe_float(value: Any) -> float | None:
    try:
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return None
            return float(value.detach().float().mean().item())
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _sanitize_metric_part(value: Any, max_len: int = 64) -> str:
    text = str(value) if value is not None else "unknown"
    text = text.strip() or "unknown"
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    text = text.strip("._-") or "unknown"
    return text[:max_len]


def _source_name(meta: Any) -> str:
    if not isinstance(meta, Mapping):
        return "unknown"
    for key in ("source", "dataset_name", "dataset", "path", "dataset_path"):
        value = meta.get(key)
        if value:
            return str(value)
    return "unknown"


def _tensor_stats(metric_base: str, values: torch.Tensor, metrics: dict[str, float]) -> None:
    values = values.detach().float().reshape(-1)
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return
    metrics[f"{metric_base}_mean"] = float(values.mean().item())
    metrics[f"{metric_base}_p95"] = float(torch.quantile(values, 0.95).item())
    metrics[f"{metric_base}_max"] = float(values.max().item())


def _bool_mean(metric_name: str, values: torch.Tensor, metrics: dict[str, float]) -> None:
    values = values.detach().float().reshape(-1)
    if values.numel() == 0:
        return
    metrics[metric_name] = float(values.mean().item())


def _get_flat_tensor(batch: Mapping[str, Any], key: str) -> torch.Tensor | None:
    value = batch.get(key)
    if not isinstance(value, torch.Tensor):
        return None
    return value.detach().reshape(-1)


def _context_modes(batch: Mapping[str, Any]) -> torch.Tensor | None:
    modes = _get_flat_tensor(batch, "context_sub_mode")
    if modes is None:
        return None
    return modes.long()


def collect_loss_component_metrics(losses: Mapping[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    total = _safe_float(losses.get("total_loss"))
    action = _safe_float(losses.get("action_loss"))
    action_weighted = _safe_float(losses.get("action_loss_weighted"))
    lm = _safe_float(losses.get("lm_loss"))
    lm_weighted = _safe_float(losses.get("lm_loss_weighted"))
    discrete = _safe_float(losses.get("discrete_action_loss"))
    discrete_weighted = _safe_float(losses.get("discrete_action_loss_weighted"))
    action_weight = _safe_float(losses.get("objective_action_weight"))

    for name, value in (
        ("total", total),
        ("action", action),
        ("action_weighted", action_weighted),
        ("lm", lm),
        ("lm_weighted", lm_weighted),
        ("discrete_action", discrete),
        ("discrete_action_weighted", discrete_weighted),
        ("objective_action_weight", action_weight),
    ):
        if value is not None and math.isfinite(value):
            metrics[f"diag/loss/{name}"] = value

    if total is not None and math.isfinite(total) and abs(total) > 1e-12:
        for name, value in (
            ("action_weighted_frac", action_weighted),
            ("lm_weighted_frac", lm_weighted),
            ("discrete_action_weighted_frac", discrete_weighted),
        ):
            if value is not None and math.isfinite(value):
                metrics[f"diag/loss/{name}"] = value / total
    return metrics


def collect_ddp_rank_metrics(losses: Mapping[str, Any], output: Mapping[str, Any]) -> dict[str, float]:
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return {}

    scalar_items: list[tuple[str, Any]] = [
        ("loss_total", losses.get("total_loss")),
        ("loss_action", losses.get("action_loss")),
        ("loss_lm", losses.get("lm_loss")),
        ("loss_discrete_action", losses.get("discrete_action_loss")),
        ("fm_loss_rel", output.get("loss_rel")),
        ("fm_loss_abs_scaled", output.get("loss_abs_scaled")),
        ("fm_abs_loss_scale", output.get("abs_loss_scale")),
        ("fm_abs_loss_effective_scale", output.get("abs_loss_effective_scale")),
        ("fm_abs_loss_warmup_mult", output.get("abs_loss_warmup_mult")),
    ]
    loss_per_sample = output.get("fm_loss_per_sample")
    if isinstance(loss_per_sample, torch.Tensor) and loss_per_sample.numel() > 0:
        scalar_items.append(("fm_loss_per_sample_max", loss_per_sample.detach().float().max()))
    abs_per_sample = output.get("fm_loss_abs_scaled_per_sample")
    if isinstance(abs_per_sample, torch.Tensor) and abs_per_sample.numel() > 0:
        scalar_items.append(("fm_loss_abs_scaled_per_sample_max", abs_per_sample.detach().float().max()))

    device = _infer_device(losses, output)
    values = []
    for _, value in scalar_items:
        scalar = _safe_float(value)
        if scalar is None or not math.isfinite(scalar):
            scalar = float("nan")
        values.append(float(scalar))

    local = torch.tensor(values, device=device, dtype=torch.float32)
    gathered = [torch.empty_like(local) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(gathered, local)
    table = torch.stack(gathered, dim=0)

    metrics: dict[str, float] = {
        "diag/ddp/rank_world_size": float(torch.distributed.get_world_size()),
    }
    for col, (name, _) in enumerate(scalar_items):
        vals = table[:, col]
        vals = vals[torch.isfinite(vals)]
        if vals.numel() == 0:
            continue
        mean = vals.mean()
        std = vals.std(unbiased=False) if vals.numel() > 1 else vals.new_zeros(())
        metrics[f"diag/ddp/{name}_rank_mean"] = float(mean.item())
        metrics[f"diag/ddp/{name}_rank_std"] = float(std.item())
        metrics[f"diag/ddp/{name}_rank_min"] = float(vals.min().item())
        metrics[f"diag/ddp/{name}_rank_max"] = float(vals.max().item())
    return metrics


def _infer_device(losses: Mapping[str, Any], output: Mapping[str, Any]) -> torch.device:
    for container in (losses, output):
        for value in container.values():
            if isinstance(value, torch.Tensor):
                return value.device
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def collect_extended_batch_metrics(
    batch: Mapping[str, Any],
    output: Mapping[str, Any],
    *,
    max_source_metrics: int,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    metrics.update(_context_mix_metrics(batch))
    metrics.update(_und_ar_mask_metrics(batch))
    metrics.update(_trajectory_flag_metrics(batch))
    metrics.update(_sample_identity_metrics(batch))
    metrics.update(_source_context_metrics(batch, max_source_metrics=max_source_metrics))
    metrics.update(_context_loss_metrics(batch, output))
    metrics.update(_discrete_action_metrics(batch, output))
    return metrics


def _context_mix_metrics(batch: Mapping[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    modes = _context_modes(batch)
    if modes is None or modes.numel() == 0:
        return metrics
    valid = modes >= 0
    if not valid.any():
        return metrics
    modes = modes[valid]
    total = float(modes.numel())
    metrics["diag/context_mix/sample_count"] = total
    for mode_id, mode_name in CONTEXT_MODE_NAMES.items():
        count = float((modes == mode_id).sum().item())
        metrics[f"diag/context_mix/count/{mode_name}"] = count
        metrics[f"diag/context_mix/frac/{mode_name}"] = count / max(total, 1.0)

    has_cot = _get_flat_tensor(batch, "context_has_cot")
    if has_cot is not None and has_cot.numel() > 0:
        _bool_mean("diag/context_mix/has_cot_frac", has_cot.bool(), metrics)
    else:
        cot_modes = [mode for mode in CONTEXT_MODE_NAMES if get_context_mode_spec(mode).has_cot_label]
        _bool_mean(
            "diag/context_mix/has_cot_frac",
            torch.stack([modes == mode for mode in cot_modes]).any(dim=0),
            metrics,
        )

    has_summary = _get_flat_tensor(batch, "context_has_summary")
    if has_summary is not None and has_summary.numel() > 0:
        _bool_mean("diag/context_mix/has_summary_frac", has_summary.bool(), metrics)

    has_future = _get_flat_tensor(batch, "context_has_future_tokens")
    if has_future is not None and has_future.numel() > 0:
        _bool_mean("diag/context_mix/future_token_sample_frac", has_future.bool(), metrics)
    else:
        future_modes = [mode for mode in CONTEXT_MODE_NAMES if get_context_mode_spec(mode).has_future_tokens]
        _bool_mean(
            "diag/context_mix/future_token_sample_frac",
            torch.stack([modes == mode for mode in future_modes]).any(dim=0),
            metrics,
        )

    has_lm_labels = _get_flat_tensor(batch, "context_lm_label_enabled")
    if has_lm_labels is not None and has_lm_labels.numel() > 0:
        _bool_mean("diag/context_mix/lm_label_sample_frac", has_lm_labels.bool(), metrics)

    fut_count = _get_flat_tensor(batch, "context_future_token_count")
    if fut_count is not None and fut_count.numel() > 0:
        _tensor_stats("diag/context_mix/future_tokens_per_sample", fut_count.float(), metrics)
    return metrics


def _und_ar_mask_metrics(batch: Mapping[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    und_ar_mask = batch.get("und_ar_mask")
    if not isinstance(und_ar_mask, torch.Tensor) or und_ar_mask.numel() == 0:
        return metrics
    ar = und_ar_mask.detach().long()
    valid = torch.ones_like(ar, dtype=torch.bool)
    attention_mask = batch.get("attention_mask")
    if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == ar.ndim:
        length = min(attention_mask.shape[-1], ar.shape[-1])
        ar = ar[..., :length]
        valid = attention_mask.detach()[..., :length].bool()
    values = ar[valid]
    if values.numel() == 0:
        return metrics
    total = float(values.numel())
    prompt = values == 0
    cot = values == 1
    future = values >= 2
    thresholds = batch.get("gen_block_threshold")
    if isinstance(thresholds, torch.Tensor):
        thresholds = thresholds.detach().to(device=ar.device, dtype=ar.dtype)
        if thresholds.ndim == 0:
            thresholds = thresholds.reshape(1, 1)
        elif thresholds.ndim == 1:
            thresholds = thresholds[:, None]
        if thresholds.shape[0] != ar.shape[0]:
            thresholds = torch.ones(ar.shape[0], 1, dtype=ar.dtype, device=ar.device)
    else:
        thresholds = torch.ones(ar.shape[0], 1, dtype=ar.dtype, device=ar.device)
    blocked_mask = ar >= thresholds
    blocked = blocked_mask[valid]
    metrics["diag/und_ar_mask/token_frac/prompt_visible"] = float(prompt.sum().item()) / total
    metrics["diag/und_ar_mask/token_frac/cot_or_summary_blocked"] = (
        float((cot & blocked).sum().item()) / total
    )
    metrics["diag/und_ar_mask/token_frac/future_blocked"] = float((future & blocked).sum().item()) / total
    metrics["diag/und_ar_mask/blocked_token_frac"] = float(blocked.sum().item()) / total

    sample_valid = valid.any(dim=-1)
    if sample_valid.any():
        sample_cot = ((ar == 1) & blocked_mask & valid).any(dim=-1)[sample_valid]
        sample_future = ((ar >= 2) & blocked_mask & valid).any(dim=-1)[sample_valid]
        _bool_mean("diag/und_ar_mask/sample_frac/has_cot_or_summary_blocked", sample_cot, metrics)
        _bool_mean("diag/und_ar_mask/sample_frac/has_future_blocked", sample_future, metrics)
    return metrics


def _trajectory_flag_metrics(batch: Mapping[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    action_input = _as_mapping(batch.get("action_input"))
    action = action_input.get("action")
    if not isinstance(action, torch.Tensor) or action.ndim != 3 or action.shape[-1] < 2:
        return metrics
    action_f = action.detach().float()
    xy = action_f[..., :2]
    endpoint = xy.cumsum(dim=1)[:, -1, :]
    path_len = xy.pow(2).sum(dim=-1).sqrt().sum(dim=1)
    lateral_ratio = endpoint[:, 1].abs() / (endpoint[:, 0].abs() + 1e-6)
    rms = action_f[..., : min(4, action_f.shape[-1])].pow(2).mean(dim=(1, 2)).sqrt()

    _bool_mean("diag/data/trajectory_flags/lateral_ratio_gt_0p05_frac", lateral_ratio > 0.05, metrics)
    _bool_mean("diag/data/trajectory_flags/lateral_ratio_gt_0p15_frac", lateral_ratio > 0.15, metrics)
    _bool_mean("diag/data/trajectory_flags/endpoint_x_small_frac", endpoint[:, 0].abs() < 0.1, metrics)
    _bool_mean("diag/data/trajectory_flags/near_zero_action_frac", rms < 1e-3, metrics)
    _bool_mean("diag/data/trajectory_flags/short_path_frac", path_len < 1.0, metrics)

    if action_f.shape[-1] >= 4:
        max_abs_dyaw = action_f[..., 3].abs().max(dim=1).values
        turn5 = max_abs_dyaw > math.radians(5.0)
        turn15 = max_abs_dyaw > math.radians(15.0)
        _bool_mean("diag/data/trajectory_flags/turn_gt_5deg_frac", turn5, metrics)
        _bool_mean("diag/data/trajectory_flags/turn_gt_15deg_frac", turn15, metrics)
        _bool_mean("diag/data/trajectory_flags/straight_frac", (~turn5) & (lateral_ratio <= 0.05), metrics)
    return metrics


def _sample_identity_metrics(batch: Mapping[str, Any]) -> dict[str, float]:
    metas = batch.get("sample_meta") or []
    if not isinstance(metas, list) or not metas:
        return {}
    sources = []
    paths = []
    source_episodes = []
    dataset_episodes = []
    episode_interleave_count = 0
    for meta in metas:
        if not isinstance(meta, Mapping):
            continue
        source = _source_name(meta)
        sources.append(source)
        path = meta.get("dataset_path") or meta.get("path") or source
        paths.append(str(path))
        if meta.get("batch_mixing_episode_interleave"):
            episode_interleave_count += 1
        episode = meta.get("episode_index")
        if episode is None:
            episode = meta.get("trajectory_id")
        if episode is not None:
            source_episodes.append((source, str(episode)))
            dataset_episodes.append((str(path), str(episode)))
    n = float(len(metas))
    metrics = {
        "diag/data/sample_identity/unique_source_count": float(len(set(sources))),
        "diag/data/sample_identity/unique_dataset_path_count": float(len(set(paths))),
        "diag/data/sample_identity/episode_interleave_frac": float(episode_interleave_count) / max(n, 1.0),
    }
    if source_episodes:
        counts = Counter(source_episodes)
        ratio = float(len(counts)) / n
        max_frac = float(max(counts.values())) / n
        metrics["diag/data/sample_identity/unique_episode_ratio"] = ratio
        metrics["diag/data/sample_identity/max_same_episode_frac"] = max_frac
        metrics["diag/data/sample_identity/unique_source_episode_ratio"] = ratio
        metrics["diag/data/sample_identity/max_same_source_episode_frac"] = max_frac
    if dataset_episodes:
        counts = Counter(dataset_episodes)
        metrics["diag/data/sample_identity/unique_dataset_episode_ratio"] = float(len(counts)) / n
        metrics["diag/data/sample_identity/max_same_dataset_episode_frac"] = float(max(counts.values())) / n
    return metrics


def _source_context_metrics(batch: Mapping[str, Any], *, max_source_metrics: int) -> dict[str, float]:
    modes = _context_modes(batch)
    metas = batch.get("sample_meta") or []
    if modes is None or modes.numel() == 0 or not isinstance(metas, list):
        return {}
    n = min(len(metas), int(modes.numel()))
    if n <= 0:
        return {}
    source_counts = Counter(_source_name(metas[idx]) for idx in range(n))
    top_sources = {source for source, _ in source_counts.most_common(max_source_metrics)}
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    for idx in range(n):
        source = _source_name(metas[idx])
        if source not in top_sources:
            continue
        mode_name = CONTEXT_MODE_NAMES.get(int(modes[idx].item()), "unknown")
        pair_counts[(source, mode_name)] += 1

    metrics: dict[str, float] = {}
    for (source, mode_name), count in sorted(pair_counts.items()):
        source_key = _sanitize_metric_part(source)
        metrics[f"diag/source_context_count/{source_key}/{mode_name}"] = float(count)
        metrics[f"diag/source_context_frac/{source_key}/{mode_name}"] = float(count) / max(float(n), 1.0)
    return metrics


def _context_loss_metrics(batch: Mapping[str, Any], output: Mapping[str, Any]) -> dict[str, float]:
    modes = _context_modes(batch)
    if modes is None or modes.numel() == 0:
        return {}
    metrics: dict[str, float] = {}
    rel = output.get("fm_loss_per_sample")
    abs_raw = output.get("fm_loss_abs_per_sample")
    abs_scaled = output.get("fm_loss_abs_scaled_per_sample")
    tensors = {
        "loss_rel": rel,
        "loss_abs": abs_raw,
        "loss_abs_scaled": abs_scaled,
    }
    n = int(modes.numel())
    for metric_name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            continue
        values = tensor.detach().float().reshape(-1)
        m = min(n, int(values.numel()))
        if m <= 0:
            continue
        values = values[:m]
        mode_values = modes[:m].to(device=values.device)
        for mode_id, mode_name in CONTEXT_MODE_NAMES.items():
            selected = values[mode_values == mode_id]
            selected = selected[torch.isfinite(selected)]
            if selected.numel() == 0:
                continue
            metric_base = f"diag/context_loss/{metric_name}/{mode_name}"
            metrics[metric_base] = float(selected.mean().item())
            metrics[f"{metric_base}_p95"] = float(torch.quantile(selected, 0.95).item())
            metrics[f"{metric_base}_max"] = float(selected.max().item())
            metrics[f"diag/context_loss/count/{mode_name}"] = float(selected.numel())
    return metrics


def _discrete_action_metrics(batch: Mapping[str, Any], output: Mapping[str, Any]) -> dict[str, float]:
    action_input = _as_mapping(batch.get("action_input"))
    target = action_input.get("discrete_action_target")
    if not isinstance(target, torch.Tensor):
        return {}
    target = target.detach().long().reshape(-1)
    valid = target >= 0
    if not valid.any():
        return {}
    target_valid = target[valid]
    logits = output.get("discrete_action_logits")
    logit_classes = int(logits.shape[-1]) if isinstance(logits, torch.Tensor) and logits.ndim == 2 else 0
    num_classes = max(4, int(target_valid.max().item()) + 1, logit_classes)
    counts = torch.bincount(target_valid.cpu(), minlength=num_classes).float()
    probs = counts / counts.sum().clamp(min=1.0)
    metrics: dict[str, float] = {
        "diag/discrete_action/target_valid_frac": float(valid.float().mean().item()),
    }
    for idx, count in enumerate(counts.tolist()):
        metrics[f"diag/discrete_action/target_count/class_{idx}"] = float(count)
        metrics[f"diag/discrete_action/target_frac/class_{idx}"] = float(probs[idx].item())
    nz = probs[probs > 0]
    entropy = -(nz * nz.log()).sum()
    metrics["diag/discrete_action/target_entropy"] = float(entropy.item())
    metrics["diag/discrete_action/target_entropy_norm"] = float((entropy / math.log(num_classes)).item()) if num_classes > 1 else 0.0
    metrics["diag/discrete_action/majority_baseline_accuracy"] = float(probs.max().item())

    if isinstance(logits, torch.Tensor) and logits.ndim == 2:
        logits = logits.detach().float()
        m = min(int(logits.shape[0]), int(target.shape[0]))
        logits = logits[:m]
        target_m = target[:m].to(device=logits.device)
        valid_m = target_m >= 0
        if valid_m.any():
            probs_pred = logits.softmax(dim=-1)
            pred = probs_pred.argmax(dim=-1)
            entropy_pred = -(probs_pred.clamp(min=1e-12) * probs_pred.clamp(min=1e-12).log()).sum(dim=-1)
            pred_valid = pred[valid_m]
            target_valid_m = target_m[valid_m]
            correct = pred_valid == target_valid_m
            accuracy = float(correct.float().mean().item())
            metrics["diag/discrete_action/pred_entropy_mean"] = float(entropy_pred[valid_m].mean().item())
            metrics["diag/discrete_action/accuracy"] = accuracy
            metrics["diag/discrete_action/accuracy_minus_majority_baseline"] = (
                accuracy - metrics["diag/discrete_action/majority_baseline_accuracy"]
            )

            pred_counts = torch.bincount(pred_valid.detach().cpu(), minlength=num_classes).float()
            confusion = torch.zeros((num_classes, num_classes), dtype=torch.float32)
            for t, p in zip(target_valid_m.detach().cpu().tolist(), pred_valid.detach().cpu().tolist()):
                if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes:
                    confusion[int(t), int(p)] += 1.0
            recalls = []
            precisions = []
            for idx in range(num_classes):
                pred_count = float(pred_counts[idx].item())
                target_count = float(counts[idx].item())
                tp = float(confusion[idx, idx].item())
                metrics[f"diag/discrete_action/pred_count/class_{idx}"] = pred_count
                metrics[f"diag/discrete_action/pred_frac/class_{idx}"] = pred_count / max(1.0, float(pred_counts.sum().item()))
                metrics[f"diag/discrete_action/true_positive/class_{idx}"] = tp
                if target_count > 0:
                    recall = tp / target_count
                    metrics[f"diag/discrete_action/recall/class_{idx}"] = recall
                    recalls.append(recall)
                if pred_count > 0:
                    precision = tp / pred_count
                    metrics[f"diag/discrete_action/precision/class_{idx}"] = precision
                    precisions.append(precision)
                for pred_idx in range(num_classes):
                    count = float(confusion[idx, pred_idx].item())
                    if count > 0:
                        metrics[f"diag/discrete_action/confusion/target_{idx}_pred_{pred_idx}"] = count
            if recalls:
                metrics["diag/discrete_action/balanced_accuracy"] = float(sum(recalls) / len(recalls))
                metrics["diag/discrete_action/worst_class_recall"] = float(min(recalls))
            if precisions:
                metrics["diag/discrete_action/macro_precision"] = float(sum(precisions) / len(precisions))
    return metrics


def build_spike_diagnostic_summary(
    batch: Mapping[str, Any],
    output: Mapping[str, Any],
    *,
    max_source_metrics: int,
    max_samples: int = 32,
) -> dict[str, Any]:
    metrics = collect_extended_batch_metrics(batch, output, max_source_metrics=max_source_metrics)
    return {
        "metrics": metrics,
        "samples": _spike_sample_rows(batch, output, max_samples=max_samples),
    }


def _spike_sample_rows(batch: Mapping[str, Any], output: Mapping[str, Any], *, max_samples: int) -> list[dict[str, Any]]:
    metas = batch.get("sample_meta") or []
    if not isinstance(metas, list):
        metas = []
    modes = _context_modes(batch)
    rel = output.get("fm_loss_per_sample")
    abs_scaled = output.get("fm_loss_abs_scaled_per_sample")
    action_input = _as_mapping(batch.get("action_input"))
    action = action_input.get("action")

    n = len(metas)
    for value in (modes, rel, abs_scaled, action):
        if isinstance(value, torch.Tensor) and value.ndim > 0:
            n = max(n, int(value.shape[0]))
    n = min(n, max_samples)

    rows: list[dict[str, Any]] = []
    for idx in range(n):
        meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], Mapping) else {}
        row: dict[str, Any] = {
            "batch_index": idx,
            "source": _source_name(meta),
            "dataset_path": meta.get("dataset_path") if isinstance(meta, Mapping) else None,
            "episode_index": meta.get("episode_index") if isinstance(meta, Mapping) else None,
            "trajectory_id": meta.get("trajectory_id") if isinstance(meta, Mapping) else None,
            "step_index": meta.get("step_index") if isinstance(meta, Mapping) else None,
            "base_index": meta.get("base_index") if isinstance(meta, Mapping) else None,
        }
        if isinstance(modes, torch.Tensor) and idx < modes.numel():
            mode_id = int(modes.reshape(-1)[idx].item())
            row["context_mode"] = CONTEXT_MODE_NAMES.get(mode_id, "unknown")
        if isinstance(rel, torch.Tensor) and idx < rel.numel():
            row["fm_loss_per_sample"] = _safe_float(rel.reshape(-1)[idx])
        if isinstance(abs_scaled, torch.Tensor) and idx < abs_scaled.numel():
            row["fm_loss_abs_scaled_per_sample"] = _safe_float(abs_scaled.reshape(-1)[idx])
        if isinstance(action, torch.Tensor) and action.ndim == 3 and idx < action.shape[0]:
            row.update(_trajectory_row(action.detach().float()[idx]))
        rows.append(row)
    return rows


def _trajectory_row(action: torch.Tensor) -> dict[str, float]:
    if action.ndim != 2 or action.shape[-1] < 2:
        return {}
    xy = action[:, :2]
    endpoint = xy.cumsum(dim=0)[-1]
    path = xy.pow(2).sum(dim=-1).sqrt().sum()
    result = {
        "target_path_xy": float(path.item()),
        "target_endpoint_x": float(endpoint[0].item()),
        "target_abs_endpoint_y": float(endpoint[1].abs().item()),
        "target_lateral_ratio": float((endpoint[1].abs() / (endpoint[0].abs() + 1e-6)).item()),
    }
    if action.shape[-1] >= 4:
        max_abs_dyaw = action[:, 3].abs().max()
        result["target_max_abs_dyaw"] = float(max_abs_dyaw.item())
        result["turn_gt_5deg"] = float(max_abs_dyaw.item() > math.radians(5.0))
        result["turn_gt_15deg"] = float(max_abs_dyaw.item() > math.radians(15.0))
    return result
