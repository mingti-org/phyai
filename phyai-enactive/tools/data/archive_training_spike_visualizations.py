#!/usr/bin/env python3
"""Archive Enactive training spike visualizations into one stable directory.

``training_diagnostics/spikes/step_*`` is a rolling queue and old spike dumps
can be evicted while training continues. This tool materializes the retained
spike samples into a stable archive under ``outputs/training_analysis`` so a monitor can
inspect them later without racing the training process.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.data import visualize_training_spike_samples as spike_viz  # noqa: E402


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return default


def _resolve(path: Path | None) -> Path | None:
    if path is None:
        return None
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _default_archive_dir(training_output_dir: Path) -> Path:
    return (
        PROJECT_ROOT
        / "outputs"
        / "training_analysis"
        / "training_spike_visualizations"
        / training_output_dir.name
    )


def _step_from_name(path: Path) -> int | None:
    name = path.name
    if not name.startswith("step_"):
        return None
    try:
        return int(name.split("_", 2)[1])
    except (IndexError, ValueError):
        return None


def _list_spike_dirs(training_output_dir: Path, *, since_step: int | None, latest: int | None) -> list[Path]:
    root = training_output_dir / "training_diagnostics" / "spikes"
    dirs = [p for p in root.glob("step_*") if p.is_dir()]
    if since_step is not None:
        dirs = [p for p in dirs if (_step_from_name(p) or -1) >= int(since_step)]
    dirs = sorted(dirs, key=lambda p: (p.stat().st_mtime, p.name))
    if latest is not None and latest > 0:
        dirs = dirs[-int(latest):]
    return dirs


def _nested(data: dict[str, Any], *keys: str) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _float(data: dict[str, Any], key: str) -> float | None:
    value = data.get(key)
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _metric_summary(spike_dir: Path) -> dict[str, Any]:
    metrics = _read_json(spike_dir / "metrics.json", {})
    diagnostic = metrics.get("diagnostic_metrics") if isinstance(metrics, dict) else {}
    diagnostic = diagnostic if isinstance(diagnostic, dict) else {}
    losses = metrics.get("losses") if isinstance(metrics, dict) else {}
    losses = losses if isinstance(losses, dict) else {}

    source_frac = {
        k.removeprefix("diag/source_frac/"): v
        for k, v in diagnostic.items()
        if isinstance(k, str) and k.startswith("diag/source_frac/")
    }
    source_loss = {
        k.removeprefix("diag/fm/loss_source/"): v
        for k, v in diagnostic.items()
        if isinstance(k, str) and k.startswith("diag/fm/loss_source/")
    }
    context_frac = {
        k.removeprefix("diag/context_mix/frac/"): v
        for k, v in diagnostic.items()
        if isinstance(k, str) and k.startswith("diag/context_mix/frac/")
    }
    return {
        "global_step": metrics.get("global_step"),
        "rank": metrics.get("rank"),
        "reasons": metrics.get("reasons", []),
        "losses": {
            "total_loss": losses.get("total_loss"),
            "action_loss": losses.get("action_loss"),
            "lm_loss": losses.get("lm_loss"),
            "discrete_action_loss": losses.get("discrete_action_loss"),
        },
        "fm": {
            "loss_rel": diagnostic.get("diag/fm/loss_rel"),
            "loss_abs_scaled": diagnostic.get("diag/fm/loss_abs_scaled"),
            "loss_per_sample_p95": diagnostic.get("diag/fm/loss_per_sample_p95"),
            "loss_per_sample_max": diagnostic.get("diag/fm/loss_per_sample_max"),
        },
        "grad": {
            "trainer_global": diagnostic.get("diag/grad_norm/trainer_global"),
            "clip_scale": diagnostic.get("diag/grad_clip_scale_est/trainer_global"),
        },
        "source_frac": source_frac,
        "source_loss": source_loss,
        "context_frac": context_frac,
    }


def _short_sources(summary: dict[str, Any]) -> str:
    source_loss = summary.get("source_loss") or {}
    if not isinstance(source_loss, dict) or not source_loss:
        source_frac = summary.get("source_frac") or {}
        if not isinstance(source_frac, dict) or not source_frac:
            return ""
        items = sorted(source_frac.items(), key=lambda kv: float(kv[1]), reverse=True)
        return ", ".join(f"{k}:{float(v):.2f}" for k, v in items[:4])
    items = sorted(
        source_loss.items(),
        key=lambda kv: float(kv[1]) if isinstance(kv[1], (int, float)) else float("-inf"),
        reverse=True,
    )
    return ", ".join(f"{k}:{float(v):.3g}" for k, v in items[:4] if isinstance(v, (int, float)))


def _sample_spike_reason(sample: dict[str, Any]) -> str:
    diagnosis = str(sample.get("diagnosis") or "").strip()
    if not diagnosis or not spike_viz._is_spike_diagnosis(diagnosis):
        return ""
    return diagnosis


def _is_sample_spike(sample: dict[str, Any], *, require_reason: bool) -> bool:
    if not require_reason:
        return True
    return bool(_sample_spike_reason(sample))


def _rel_link(root: Path, target: Path) -> str:
    try:
        return str(target.relative_to(root))
    except ValueError:
        return str(target)


def _archive_one(
    *,
    spike_dir: Path,
    archive_root: Path,
    args: argparse.Namespace,
    data_ctx: spike_viz.SampleConfigContext,
) -> dict[str, Any]:
    spike_out = archive_root / "spikes" / spike_dir.name
    summary_path = spike_out / "summary.json"
    status = "skipped"
    error = None
    if args.force or not summary_path.exists():
        try:
            if args.force and spike_out.exists():
                shutil.rmtree(spike_out)
            records, _ = spike_viz._records_from_spike(spike_dir)
            selected = spike_viz._rank_records(records, args.sort_by, max(1, int(args.top_k)))
            understander_frames = data_ctx.history["num_frames"]
            spike_out.mkdir(parents=True, exist_ok=True)

            summaries: list[dict[str, Any]] = []
            errors: list[dict[str, str]] = []
            for rec in selected:
                try:
                    fast_diagnosis = spike_viz._record_fast_diagnosis(rec)
                    if args.require_sample_reason and not spike_viz._is_spike_diagnosis(fast_diagnosis):
                        continue
                    sample_summary = spike_viz._plot_sample(
                        record=rec,
                        spike_dir=spike_dir,
                        output_dir=spike_out,
                        data_ctx=data_ctx,
                        video_key=args.video_key,
                        max_window_frames=args.max_window_frames,
                    )
                    if _is_sample_spike(sample_summary, require_reason=args.require_sample_reason):
                        sample_summary["spike_reason"] = _sample_spike_reason(sample_summary)
                        summaries.append(sample_summary)
                    else:
                        png = sample_summary.get("png")
                        if png:
                            try:
                                Path(png).unlink(missing_ok=True)
                            except OSError:
                                pass
                except Exception as exc:
                    errors.append(
                        {
                            "batch_index": str(rec.batch_index),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )

            local_summary = {
                "spike_dir": str(spike_dir),
                "archive_dir": str(spike_out),
                "archive_policy": "reasoned_spike_samples_only"
                if args.require_sample_reason
                else "top_k_candidate_samples",
                "sort_by": args.sort_by,
                "top_k": int(args.top_k),
                "require_sample_reason": bool(args.require_sample_reason),
                "understander_frames": understander_frames,
                "samples": summaries,
                "errors": errors,
                "metrics": _metric_summary(spike_dir),
            }
            summary_path.write_text(
                json.dumps(local_summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            spike_viz._write_report(spike_out, spike_dir, summaries)
            status = "archived"
        except Exception as exc:
            status = "error"
            error = f"{type(exc).__name__}: {exc}"

    local = _read_json(summary_path, {})
    samples = local.get("samples") if isinstance(local, dict) else []
    errors = local.get("errors") if isinstance(local, dict) else []
    metric = _metric_summary(spike_dir) if spike_dir.exists() else (local.get("metrics") if isinstance(local, dict) else {})
    return {
        "spike": spike_dir.name,
        "spike_dir": str(spike_dir),
        "archive_dir": str(spike_out),
        "status": status,
        "error": error,
        "sample_count": len(samples) if isinstance(samples, list) else 0,
        "error_count": len(errors) if isinstance(errors, list) else 0,
        "metrics": metric,
        "samples": samples if isinstance(samples, list) else [],
    }


def _write_master_index(archive_root: Path, entries: list[dict[str, Any]]) -> None:
    archive_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "archive_root": str(archive_root),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "entry_count": len(entries),
        "entries": entries,
    }
    (archive_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Training Spike Visualization Archive",
        "",
        f"- updated_at: `{manifest['updated_at']}`",
        f"- archive_root: `{archive_root}`",
        f"- entries: `{len(entries)}`",
        "",
        "| spike | status | total | rel | abs_scaled | max_sample | clip | sources | samples |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for entry in sorted(entries, key=lambda e: str(e.get("spike", ""))):
        metrics = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
        losses = metrics.get("losses") if isinstance(metrics.get("losses"), dict) else {}
        fm = metrics.get("fm") if isinstance(metrics.get("fm"), dict) else {}
        grad = metrics.get("grad") if isinstance(metrics.get("grad"), dict) else {}
        spike_link = _rel_link(archive_root, Path(entry["archive_dir"]) / "index.md")
        sample_links = []
        for sample in entry.get("samples") or []:
            png = sample.get("png") if isinstance(sample, dict) else None
            if png:
                reason = sample.get("spike_reason") or sample.get("diagnosis") or ""
                label = f"#{sample.get('batch_index')} {reason}".strip()
                sample_links.append(f"[{label}]({_rel_link(archive_root, Path(png))})")
        if len(sample_links) > 6:
            sample_links = sample_links[:6] + [f"+{len(sample_links) - 6}"]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"[{entry['spike']}]({spike_link})",
                    str(entry.get("status")),
                    _fmt(losses.get("total_loss")),
                    _fmt(fm.get("loss_rel")),
                    _fmt(fm.get("loss_abs_scaled")),
                    _fmt(fm.get("loss_per_sample_max")),
                    _fmt(grad.get("clip_scale")),
                    _short_sources(metrics),
                    " ".join(sample_links),
                ]
            )
            + " |"
        )
    lines.append("")
    (archive_root / "index.md").write_text("\n".join(lines), encoding="utf-8")


def _fmt(value: Any) -> str:
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            return f"{float(value):.4g}"
    return ""


def run_once(args: argparse.Namespace) -> Path:
    training_output_dir = _resolve(args.training_output_dir)
    if training_output_dir is None:
        raise ValueError("--training-output-dir is required")
    archive_root = _resolve(args.archive_dir) or _default_archive_dir(training_output_dir)
    if args.reset_archive and (archive_root / "spikes").exists():
        shutil.rmtree(archive_root / "spikes")
    archive_root.mkdir(parents=True, exist_ok=True)
    data_ctx = spike_viz._load_sample_config(_resolve(args.data_config), args.model_config)

    entries: list[dict[str, Any]] = []
    for spike_dir in _list_spike_dirs(training_output_dir, since_step=args.since_step, latest=args.latest):
        entries.append(
            _archive_one(
                spike_dir=spike_dir,
                archive_root=archive_root,
                args=args,
                data_ctx=data_ctx,
            )
        )
    _write_master_index(archive_root, entries)
    return archive_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-output-dir", type=Path, default=None, required=True)
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Stable output root. Default: outputs/training_analysis/training_spike_visualizations/<run-name>.",
    )
    parser.add_argument("--data-config", type=Path, default=None)
    parser.add_argument("--latest", type=int, default=None, help="Archive only the latest N retained spike dumps.")
    parser.add_argument("--since-step", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=10, help="Samples per spike dump. Use 10 for current local batch.")
    parser.add_argument("--sort-by", choices=["both", "abs_scaled", "rel"], default="both")
    parser.add_argument(
        "--require-sample-reason",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only keep sample PNGs with an explicit per-sample spike reason. Disable with --no-require-sample-reason for comparison galleries.",
    )
    parser.add_argument(
        "--reset-archive",
        action="store_true",
        help="Delete the archive's existing spikes/ directory before archiving. Use when old runs mixed normal comparison images into the spike archive.",
    )
    parser.add_argument("--model-config", type=Path, required=True, help="Resolved Model YAML or checkpoint config.json owning visual history.")
    parser.add_argument("--video-key", default="video.front")
    parser.add_argument("--max-window-frames", type=int, default=128)
    parser.add_argument("--force", action="store_true", help="Regenerate existing per-spike archives.")
    parser.add_argument("--watch", action="store_true", help="Keep archiving periodically.")
    parser.add_argument("--interval-seconds", type=float, default=300.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.watch:
        archive_root = run_once(args)
        print(f"Archive index: {archive_root / 'index.md'}")
        print(f"Manifest:      {archive_root / 'manifest.json'}")
        return

    while True:
        archive_root = run_once(args)
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Archive index: {archive_root / 'index.md'}", flush=True)
        time.sleep(max(1.0, float(args.interval_seconds)))


if __name__ == "__main__":
    main()
