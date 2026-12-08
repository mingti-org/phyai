#!/usr/bin/env python3
"""Shared sample-source loaders for model interpretability tools.

The public CLI should choose one source explicitly:

* ``--source dataset`` reads Enactive/gr00t dataset samples through the same VLA
  eval dataloader used by Enactive tools.
* ``--source closed_loop`` reads saved Habitat/Enactive closed-loop snapshots.

Both are normalized to simple ``images + instruction`` records for external
model probes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset, Subset

from enactive.runtime.inference.common.image_utils import to_pil_safe as _to_pil_safe
from onevla.onevla_build_replay_manifest import build_closed_loop_snapshot_rows


@dataclass
class VisualInstructionSample:
    sample_id: str
    episode_id: str
    step_id: int
    instruction: str
    images: list[Image.Image]
    source_path: str
    understander_indices: list[int]
    source_kind: str


def parse_snapshot_scalar(text: str, key: str) -> str:
    match = re.search(rf"^{re.escape(key)}:\s*(.*?)\s*$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def snapshot_episode_id(path: Path) -> str:
    name = path.name
    return name.split("_", 1)[0] if "_" in name else name


def _sorted_understander_paths(frame_dir: Path) -> list[Path]:
    def key(path: Path) -> tuple[int, str]:
        match = re.search(r"understander_(\d+)\.png$", path.name)
        return (int(match.group(1)) if match else 10**9, path.name)

    return sorted(frame_dir.glob("understander_*.png"), key=key)


def closed_loop_frame_paths(txt_path: Path, understander_indices: list[int]) -> list[Path]:
    """Resolve the real model-input frames for current and archived snapshots."""

    text = txt_path.read_text(errors="ignore")
    frame_dir_field = parse_snapshot_scalar(text, "frame_dir")
    if frame_dir_field:
        frame_dir = Path(frame_dir_field)
        if not frame_dir.is_absolute():
            frame_dir = txt_path.parent / frame_dir
        frame_paths = _sorted_understander_paths(frame_dir)
        if frame_paths:
            return frame_paths[: len(understander_indices)] if understander_indices else frame_paths

    per_call_dir = txt_path.parent / f"{txt_path.stem}_frames"
    per_call = [per_call_dir / f"understander_{index}.png" for index in range(len(understander_indices))]
    if per_call and all(path.exists() for path in per_call):
        return per_call
    if not understander_indices:
        return []

    frames_dir = txt_path.parent / "frames"
    episode_paths = [frames_dir / f"frame_{int(index):06d}.png" for index in understander_indices]
    return episode_paths if episode_paths and all(path.exists() for path in episode_paths) else []


def select_closed_loop_snapshot_paths(
    closed_loop_dir: str | Path,
    spec: str,
    limit: int,
    *,
    repo_root: str | Path | None = None,
) -> list[Path]:
    root = Path(closed_loop_dir)
    if not root.exists():
        return []
    all_paths = sorted(root.glob("enactive_server_snapshots/*/infer_*.txt"))
    selection = str(spec or "auto").strip()
    if not selection or selection.lower() == "auto":
        if limit <= 0 or len(all_paths) <= limit:
            return all_paths
        indexes = np.linspace(0, len(all_paths) - 1, num=limit)
        return [all_paths[int(round(index))] for index in indexes]

    by_pair: dict[tuple[str, int], Path] = {}
    by_path: dict[Path, Path] = {}
    for path in all_paths:
        text = path.read_text(errors="ignore")
        episode = parse_snapshot_scalar(text, "episode_id") or snapshot_episode_id(path.parent)
        step = parse_snapshot_scalar(text, "step_id")
        if episode and step.isdigit():
            by_pair[(episode, int(step))] = path
        by_path[path.resolve()] = path

    base = Path(repo_root).resolve() if repo_root is not None else _repo_root()
    selected: list[Path] = []
    for part in selection.split(","):
        item = part.strip()
        if not item:
            continue
        candidate = Path(item).expanduser()
        found = candidate if candidate.exists() else None
        if found is None and ":" in item:
            episode, step = item.split(":", 1)
            if step.strip().isdigit():
                found = by_pair.get((episode.strip(), int(step.strip())))
        if found is None:
            found = by_path.get((base / candidate).resolve())
        if found is not None and found not in selected:
            selected.append(found)
    return selected[:limit] if limit > 0 else selected


class IndexedIterableDataset(IterableDataset):
    """Select ordered positions from an IterableDataset without requiring __getitem__."""

    def __init__(self, dataset, indices: list[int]):
        self.dataset = dataset
        self.indices = sorted(int(i) for i in indices)

    def __iter__(self):
        if not self.indices:
            return
        targets = set(self.indices)
        max_idx = self.indices[-1]
        yielded = 0
        for pos, sample in enumerate(self.dataset):
            if pos in targets:
                yield sample
                yielded += 1
                if yielded >= len(self.indices):
                    break
            if pos >= max_idx:
                break


def select_eval_dataset(dataset, indices: list[int]):
    """Return a positional view of ``dataset`` over ``indices``.

    Streaming/iterable datasets cannot be indexed, so wrap them in
    :class:`IndexedIterableDataset`; map-style datasets use a plain ``Subset``.
    """
    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    if is_streaming_vla_dataset(dataset):
        return IndexedIterableDataset(dataset, indices)
    return Subset(dataset, indices)


def add_interpretability_source_args(
    parser: argparse.ArgumentParser,
    *,
    require_checkpoint_for_dataset: bool = True,
    fallback_to_checkpoint_for_dataset: bool = False,
    default_source: str | None = None,
    checkpoint_help: str | None = None,
) -> None:
    parser.add_argument(
        "--source",
        choices=("dataset", "closed_loop"),
        required=default_source is None,
        default=default_source,
        help=(
            "Explicit sample source. 'dataset' reads Enactive/gr00t data through --data-config; "
            "'closed_loop' reads saved eval_canary closed_loop snapshots through --closed_loop_dir."
        ),
    )
    parser.add_argument(
        "--data-checkpoint",
        default="",
        required=False,
        help=checkpoint_help
        or (
            "Enactive checkpoint used only to build dataset samples for --source dataset "
            "(processor, metadata, prompt, understander frame layout)."
        ),
    )
    parser.add_argument(
        "--data-config",
        dest="dataset_config",
        default=None,
        help="External dataset YAML; required with --source dataset.",
    )
    parser.add_argument("--dataset_backend", default="auto")
    parser.add_argument("--eval_dataset_path", default="")
    parser.add_argument("--eval_data_config", default="")
    parser.add_argument("--metadata", default="")
    parser.add_argument("--prompt_path", default="scripts/configs/prompts/cot_10img.py")
    parser.add_argument("--context_mix", default="none=1.0")
    parser.add_argument("--sample_ids", default="", help="Comma-separated dataset positions for --source dataset.")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=8,
        help="Maximum samples to analyze for either --source dataset or --source closed_loop.",
    )
    parser.add_argument("--random_sample", action="store_true")
    parser.add_argument(
        "--closed_loop_dir",
        default="",
        help="Enactive eval_canary closed_loop directory for --source closed_loop.",
    )
    parser.add_argument(
        "--steps",
        default="auto",
        help="closed_loop only: auto or comma-separated episode:step / infer_*.txt paths.",
    )
    parser.add_argument("--history-frames", type=int, default=8, help=argparse.SUPPRESS)
    parser.add_argument("--stride", type=int, default=20, help=argparse.SUPPRESS)
    parser.add_argument(
        "--max-samples-per-episode",
        type=int,
        default=8,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--episode-ids", default="", help=argparse.SUPPRESS)
    parser.add_argument("--from-infer-snapshots", action="store_true", default=True, help=argparse.SUPPRESS)
    parser.add_argument(
        "--from-episode-frames",
        dest="from_infer_snapshots",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(
        _require_checkpoint_for_dataset=bool(require_checkpoint_for_dataset),
        _fallback_to_checkpoint_for_dataset=bool(fallback_to_checkpoint_for_dataset),
    )


def validate_source_args(args: argparse.Namespace) -> None:
    source = getattr(args, "source", None)
    if source not in {"dataset", "closed_loop"}:
        raise ValueError("Pass exactly one explicit source: --source dataset or --source closed_loop")
    if source == "dataset":
        checkpoint = str(getattr(args, "data_checkpoint", "") or "").strip()
        if not checkpoint and bool(getattr(args, "_fallback_to_checkpoint_for_dataset", False)):
            checkpoint = str(getattr(args, "checkpoint", "") or "").strip()
        if getattr(args, "_require_checkpoint_for_dataset", True) and not checkpoint:
            raise ValueError("--source dataset requires --data-checkpoint")
        if not str(getattr(args, "dataset_config", "") or "").strip():
            raise ValueError("--source dataset requires --data-config")
    if source == "closed_loop" and not str(getattr(args, "closed_loop_dir", "") or "").strip():
        raise ValueError("--source closed_loop requires --closed_loop_dir")


def _resolve_data_checkpoint(args: argparse.Namespace) -> str:
    data_checkpoint = str(getattr(args, "data_checkpoint", "") or "").strip()
    if data_checkpoint:
        return data_checkpoint
    checkpoint = ""
    if bool(getattr(args, "_fallback_to_checkpoint_for_dataset", False)):
        checkpoint = str(getattr(args, "checkpoint", "") or "").strip()
    if checkpoint:
        return checkpoint
    raise ValueError("--source dataset requires --data-checkpoint")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_repo_path(path_s: str) -> Path:
    path = Path(path_s).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (_repo_root() / path).resolve()


def _row_path_keys(row: dict) -> list[Path]:
    paths: list[Path] = []
    for key in ("infer_txt", "episode_dir"):
        value = str(row.get(key) or "").strip()
        if value:
            paths.append(_resolve_repo_path(value))
    return paths


def _filter_closed_loop_rows_by_steps(rows: list[dict], steps: str) -> list[dict]:
    spec = str(steps or "auto").strip()
    if not spec or spec.lower() == "auto":
        return rows

    by_pair: dict[tuple[str, int], dict] = {}
    by_path: dict[Path, dict] = {}
    for row in rows:
        episode_id = str(row.get("episode_id") or "").strip()
        try:
            step = int(row.get("step"))
        except Exception:
            step = -1
        if episode_id and step >= 0:
            by_pair[(episode_id, step)] = row
        for path in _row_path_keys(row):
            by_path[path] = row

    selected: list[dict] = []
    seen: set[int] = set()
    for part in spec.split(","):
        item = part.strip()
        if not item:
            continue
        row = None
        if ":" in item and not Path(item).suffix:
            episode_id, step_s = item.split(":", 1)
            if step_s.strip().lstrip("-").isdigit():
                row = by_pair.get((episode_id.strip(), int(step_s.strip())))
        if row is None:
            row = by_path.get(_resolve_repo_path(item))
        if row is not None and id(row) not in seen:
            selected.append(row)
            seen.add(id(row))
    if not selected:
        raise ValueError(f"--steps selected no closed-loop snapshots: {steps}")
    return selected


def _spread_limit(items: list[dict], limit: int) -> list[dict]:
    if limit <= 0 or len(items) <= limit:
        return items
    if limit == 1:
        return [items[0]]
    idxs = [
        round(i * (len(items) - 1) / (limit - 1))
        for i in range(limit)
    ]
    return [items[i] for i in sorted(dict.fromkeys(idxs))]


def _select_dataset(dataset, indices: list[int]):
    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    if is_streaming_vla_dataset(dataset):
        return IndexedIterableDataset(dataset, indices)
    return Subset(dataset, indices)


def load_dataset_visual_instruction_samples(args: argparse.Namespace) -> list[VisualInstructionSample]:
    from enactive.modeling.models.common.registry import load_enactive_model
    from enactive_analyze_eval_attention import load_eval_dataloader

    checkpoint = _resolve_data_checkpoint(args)
    device = str(getattr(args, "device", "cpu") or "cpu")
    dtype = torch.bfloat16 if "cuda" in device else torch.float32
    model = load_enactive_model(checkpoint, torch_dtype=dtype)
    model.to(device)
    model.eval()

    dataset, collator, _processor = load_eval_dataloader(model, checkpoint, args)
    if getattr(args, "sample_ids", ""):
        indices = [int(x.strip()) for x in str(args.sample_ids).split(",") if x.strip()]
    else:
        n = min(int(getattr(args, "max_samples", 8)), len(dataset))
        if bool(getattr(args, "random_sample", False)):
            rng = np.random.RandomState(int(getattr(args, "seed", 0)))
            indices = sorted(rng.choice(len(dataset), size=n, replace=False).tolist())
        else:
            indices = list(range(n))
    if not indices:
        raise ValueError("No dataset samples selected")

    loader = DataLoader(
        _select_dataset(dataset, indices),
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )
    samples: list[VisualInstructionSample] = []
    for i, batch in enumerate(loader):
        if i >= len(indices):
            break
        understander_images = batch.get("understander_images")
        pil_images: list[Image.Image] = []
        if understander_images is not None:
            for f_idx in range(understander_images.shape[1]):
                pil_images.append(_to_pil_safe(understander_images[0, f_idx]))
        if not pil_images:
            print(f"[warn] skip dataset sample {indices[i]}: no understander_images")
            continue
        samples.append(
            VisualInstructionSample(
                sample_id=f"dataset_{indices[i]:06d}",
                episode_id=str(batch.get("episode_id", [""])[0] if batch.get("episode_id") else ""),
                step_id=int(indices[i]),
                instruction=str(batch.get("instruction", [""])[0]),
                images=pil_images,
                source_path=str(getattr(args, "dataset_config", "")),
                understander_indices=list(range(len(pil_images))),
                source_kind="dataset",
            )
        )
    if not samples:
        raise RuntimeError("No usable dataset samples with understander_images")
    return samples


def load_closed_loop_visual_instruction_samples(args: argparse.Namespace) -> list[VisualInstructionSample]:
    rows = build_closed_loop_snapshot_rows(
        closed_loop_dir=args.closed_loop_dir,
        history_frames=args.history_frames,
        stride=args.stride,
        max_samples_per_episode=args.max_samples_per_episode,
        episode_ids=args.episode_ids,
        from_infer_snapshots=args.from_infer_snapshots,
        infer_limit=0,
    )
    explicit_steps = str(getattr(args, "steps", "") or "").strip().lower() not in {"", "auto"}
    rows = _filter_closed_loop_rows_by_steps(rows, str(getattr(args, "steps", "auto") or "auto"))
    max_rows = int(getattr(args, "max_samples", 0) or 0)
    if max_rows > 0:
        rows = rows[:max_rows] if explicit_steps else _spread_limit(rows, max_rows)

    samples: list[VisualInstructionSample] = []
    for row in rows:
        images: list[Image.Image] = []
        for path_s in row.get("frame_paths") or []:
            path = Path(path_s)
            if not path.is_absolute():
                path = Path(__file__).resolve().parents[2] / path
            if path.exists():
                images.append(Image.open(path).convert("RGB"))
        if not images:
            continue
        samples.append(
            VisualInstructionSample(
                sample_id=str(row.get("sample_id") or f"closed_loop_{len(samples):06d}"),
                episode_id=str(row.get("episode_id") or ""),
                step_id=int(row.get("step") or len(samples)),
                instruction=str(row.get("instruction") or ""),
                images=images,
                source_path=str(row.get("infer_txt") or row.get("episode_dir") or args.closed_loop_dir),
                understander_indices=[int(x) for x in row.get("understander_indices") or range(len(images))],
                source_kind="closed_loop",
            )
        )
    if not samples:
        raise RuntimeError(f"No usable closed-loop snapshot samples found under {args.closed_loop_dir}")
    return samples


def load_visual_instruction_samples(args: argparse.Namespace) -> list[VisualInstructionSample]:
    validate_source_args(args)
    if args.source == "dataset":
        return load_dataset_visual_instruction_samples(args)
    return load_closed_loop_visual_instruction_samples(args)
