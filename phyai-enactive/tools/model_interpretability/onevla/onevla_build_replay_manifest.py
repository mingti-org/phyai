#!/usr/bin/env python3
"""Build closed-loop snapshot samples from Enactive closed-loop snapshot frames.

The output JSONL is intentionally model-agnostic. Each row contains the exact
RGB frames and instruction that an external VLN-CE policy should evaluate offline.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Iterable


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _as_repo_relative(path: Path) -> str:
    root = _repo_root()
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def _load_result_instructions(closed_loop_dir: Path) -> dict[str, str]:
    result_path = closed_loop_dir / "result.json"
    instructions: dict[str, str] = {}
    if not result_path.exists():
        return instructions
    with result_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            episode_id = str(row.get("episode_id") or row.get("id") or "")
            instruction = str(
                row.get("episode_instruction")
                or row.get("dataset_episode_instruction")
                or row.get("instruction")
                or ""
            )
            if episode_id and instruction:
                instructions[episode_id] = instruction
    return instructions


def _episode_id_from_dir(path: Path) -> str:
    name = path.name
    return name.split("_", 1)[0] if "_" in name else name


def _instruction_from_dir(path: Path) -> str:
    name = path.name
    if "_" not in name:
        return name.replace("_", " ")
    return name.split("_", 1)[1].replace("_", " ")


def _iter_episode_dirs(snapshot_root: Path) -> Iterable[Path]:
    for child in sorted(snapshot_root.iterdir()):
        if not child.is_dir():
            continue
        if child.name.startswith("_") or child.name in {"enactive_prompts"}:
            continue
        frames_dir = child / "frames"
        if frames_dir.is_dir() and any(frames_dir.glob("frame_*.png")):
            yield child


def _parse_scalar_field(text: str, key: str) -> str:
    match = re.search(rf"^{re.escape(key)}:\s*(.*?)\s*$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def _parse_list_field(text: str, key: str) -> list | None:
    match = re.search(rf"^{re.escape(key)}:\s*(\[.*?\])\s*$", text, flags=re.MULTILINE)
    if not match:
        return None
    try:
        value = ast.literal_eval(match.group(1))
    except (SyntaxError, ValueError):
        return None
    return value if isinstance(value, list) else None


def _select_steps(num_frames: int, stride: int, max_samples: int | None) -> list[int]:
    if num_frames <= 0:
        return []
    stride = max(1, int(stride))
    steps = list(range(0, num_frames, stride))
    if steps[-1] != num_frames - 1:
        steps.append(num_frames - 1)
    if max_samples is not None and max_samples > 0 and len(steps) > max_samples:
        if max_samples == 1:
            return [steps[-1]]
        # Keep coverage across the episode instead of just the first N steps.
        idxs = [
            round(i * (len(steps) - 1) / (max_samples - 1))
            for i in range(max_samples)
        ]
        steps = [steps[i] for i in idxs]
    return sorted(dict.fromkeys(steps))


def _history_window(frames: list[Path], step: int, history_frames: int) -> list[Path]:
    history = frames[: step + 1]
    if len(history) <= history_frames:
        return history
    if history_frames <= 1:
        return [history[-1]]
    idxs = [
        round(i * (len(history) - 1) / (history_frames - 1))
        for i in range(history_frames)
    ]
    return [history[i] for i in idxs]


def _frame_paths_from_infer_snapshot(infer_path: Path, indices: list[int]) -> list[Path]:
    """Return the exact understander frame files saved for an infer snapshot.

    Current Enactive closed-loop snapshots write ``frame_dir: enactive_inputs/...`` in
    the infer text file. Older snapshots may instead rely on per-call
    ``infer_<timestamp>_frames/understander_*.png`` or episode-level
    ``frames/frame_XXXXXX.png``.
    """
    text = infer_path.read_text(errors="ignore")
    frame_dir_field = _parse_scalar_field(text, "frame_dir")
    if frame_dir_field:
        frame_dir = Path(frame_dir_field)
        if not frame_dir.is_absolute():
            frame_dir = infer_path.parent / frame_dir
        frame_paths = sorted(
            frame_dir.glob("understander_*.png"),
            key=lambda p: (int(re.search(r"understander_(\d+)\.png$", p.name).group(1))
                           if re.search(r"understander_(\d+)\.png$", p.name) else 10**9, p.name),
        )
        if frame_paths:
            return frame_paths[: len(indices)] if indices else frame_paths

    per_call_dir = infer_path.with_suffix("")
    per_call_dir = per_call_dir.parent / f"{per_call_dir.name}_frames"
    per_call_paths = [per_call_dir / f"understander_{i}.png" for i in range(len(indices))]
    if per_call_paths and all(path.exists() for path in per_call_paths):
        return per_call_paths

    if not indices:
        return []
    episode_frames_dir = infer_path.parent / "frames"
    episode_paths = [episode_frames_dir / f"frame_{idx:06d}.png" for idx in indices]
    return [path for path in episode_paths if path.exists()]


def _spread_limit(items: list[Path], limit: int) -> list[Path]:
    if limit <= 0 or len(items) <= limit:
        return items
    if limit == 1:
        return [items[0]]
    idxs = [
        round(i * (len(items) - 1) / (limit - 1))
        for i in range(limit)
    ]
    return [items[i] for i in sorted(dict.fromkeys(idxs))]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--closed-loop-dir",
        required=True,
        help="Enactive closed_loop output dir containing result.json and enactive_server_snapshots/",
    )
    p.add_argument("--output", required=True, help="Output JSONL manifest path.")
    p.add_argument("--history-frames", type=int, default=8)
    p.add_argument("--stride", type=int, default=20)
    p.add_argument("--max-samples-per-episode", type=int, default=8)
    p.add_argument("--episode-ids", default="", help="Optional comma-separated episode ids.")
    p.add_argument(
        "--from-infer-snapshots",
        action="store_true",
        help="Use infer_*.txt understander_indices exactly instead of uniform episode-frame windows.",
    )
    p.add_argument(
        "--infer-limit",
        type=int,
        default=0,
        help="Max infer_*.txt snapshots to export after episode filtering; 0 means no global limit.",
    )
    return p.parse_args()


def build_closed_loop_snapshot_rows(
    *,
    closed_loop_dir: str | Path,
    history_frames: int = 8,
    stride: int = 20,
    max_samples_per_episode: int = 8,
    episode_ids: str = "",
    from_infer_snapshots: bool = True,
    infer_limit: int = 0,
) -> list[dict]:
    closed_loop_dir = Path(closed_loop_dir)
    snapshot_root = closed_loop_dir / "enactive_server_snapshots"
    if not snapshot_root.is_dir():
        raise FileNotFoundError(f"missing snapshot root: {snapshot_root}")

    wanted_ids = {x.strip() for x in episode_ids.split(",") if x.strip()}
    result_instructions = _load_result_instructions(closed_loop_dir)

    rows: list[dict] = []
    if from_infer_snapshots:
        infer_paths = sorted(snapshot_root.glob("*/infer_*.txt"))
        if wanted_ids:
            infer_paths = [
                p for p in infer_paths
                if _episode_id_from_dir(p.parent) in wanted_ids
            ]
        infer_paths = _spread_limit(infer_paths, infer_limit)
        for infer_path in infer_paths:
            episode_dir = infer_path.parent
            episode_id = _episode_id_from_dir(episode_dir)
            text = infer_path.read_text(errors="ignore")
            instruction = (
                _parse_scalar_field(text, "instruction")
                or result_instructions.get(episode_id)
                or _instruction_from_dir(episode_dir)
            )
            step_s = _parse_scalar_field(text, "step_id")
            step = int(step_s) if step_s.isdigit() else len(rows)
            indices = [
                int(x)
                for x in (_parse_list_field(text, "understander_indices") or [])
                if str(x).strip().lstrip("-").isdigit()
            ]
            frame_paths = _frame_paths_from_infer_snapshot(infer_path, indices)
            if not frame_paths:
                continue
            rows.append(
                {
                    "sample_id": f"{episode_id}_infer_step{step:06d}",
                    "source": "enactive_closed_loop_snapshot",
                    "closed_loop_dir": _as_repo_relative(closed_loop_dir),
                    "episode_dir": _as_repo_relative(episode_dir),
                    "infer_txt": _as_repo_relative(infer_path),
                    "episode_id": episode_id,
                    "step": step,
                    "instruction": instruction,
                    "frame_paths": [_as_repo_relative(p) for p in frame_paths],
                    "understander_indices": indices,
                    "num_episode_frames": len(list((episode_dir / "frames").glob("frame_*.png"))),
                }
            )
    else:
        for episode_dir in _iter_episode_dirs(snapshot_root):
            episode_id = _episode_id_from_dir(episode_dir)
            if wanted_ids and episode_id not in wanted_ids:
                continue
            frames = sorted((episode_dir / "frames").glob("frame_*.png"))
            if not frames:
                continue
            instruction = result_instructions.get(episode_id) or _instruction_from_dir(episode_dir)
            for step in _select_steps(
                len(frames),
                stride=stride,
                max_samples=max_samples_per_episode,
            ):
                selected = _history_window(frames, step, history_frames)
                rows.append(
                    {
                        "sample_id": f"{episode_id}_step{step:06d}",
                        "source": "enactive_closed_loop_snapshot",
                        "closed_loop_dir": _as_repo_relative(closed_loop_dir),
                        "episode_dir": _as_repo_relative(episode_dir),
                        "episode_id": episode_id,
                        "step": step,
                        "instruction": instruction,
                        "frame_paths": [_as_repo_relative(p) for p in selected],
                        "num_episode_frames": len(frames),
                    }
                )

    return rows


def main() -> None:
    args = parse_args()
    rows = build_closed_loop_snapshot_rows(
        closed_loop_dir=args.closed_loop_dir,
        history_frames=args.history_frames,
        stride=args.stride,
        max_samples_per_episode=args.max_samples_per_episode,
        episode_ids=args.episode_ids,
        from_infer_snapshots=args.from_infer_snapshots,
        infer_limit=args.infer_limit,
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"wrote {len(rows)} closed-loop snapshot samples to {out}")


if __name__ == "__main__":
    main()
