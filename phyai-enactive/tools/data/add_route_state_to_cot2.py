#!/usr/bin/env python3
"""Insert a human-readable Route State line into existing ``extra.cot2`` text.

The script only touches rows where the destination COT column is already
non-empty. It computes a lightweight route-state summary from
``observation.state`` and inserts one line after ``Instruction Progress``.
Rows that already contain ``Route State:`` are left unchanged.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from scipy.spatial.transform import Rotation


DEFAULT_COLUMN = "extra.cot2"


@dataclass(frozen=True)
class DatasetEntry:
    root: Path


@dataclass(frozen=True)
class Job:
    parquet: Path
    column: str
    state_column: str
    apply: bool


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(path: str | Path, *, base_dir: Path) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = base_dir / p
    return p.resolve()


def _dataset_entries_from_config(config_path: Path) -> list[DatasetEntry]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("datasets"), list):
        raise ValueError(f"{config_path} must contain a datasets list")
    entries: list[DatasetEntry] = []
    for item in raw["datasets"]:
        if not isinstance(item, dict):
            continue
        path = item.get("path")
        if not path:
            continue
        entries.append(DatasetEntry(root=_resolve_path(path, base_dir=_repo_root())))
    return entries


def _dataset_entries(args: argparse.Namespace) -> list[DatasetEntry]:
    entries: list[DatasetEntry] = []
    if args.config is not None:
        entries.extend(_dataset_entries_from_config(_resolve_path(args.config, base_dir=_repo_root())))
    for root in args.dataset_root or []:
        entries.append(DatasetEntry(root=_resolve_path(root, base_dir=_repo_root())))
    seen: set[Path] = set()
    unique: list[DatasetEntry] = []
    for entry in entries:
        if entry.root in seen:
            continue
        seen.add(entry.root)
        unique.append(entry)
    if not unique:
        raise ValueError("Provide --config or at least one --dataset-root")
    return unique


def _parquet_files(root: Path) -> list[Path]:
    data_root = root / "data"
    if not data_root.exists():
        return []
    return sorted(data_root.glob("chunk-*/*.parquet"))


def _dataset_has_columns(root: Path, columns: set[str]) -> bool:
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        return False
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    features = info.get("features")
    if not isinstance(features, dict):
        return False
    return columns.issubset(set(features))


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value).replace("\r\n", "\n").strip()


def _yaw_deg_from_state(states: np.ndarray) -> np.ndarray:
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 4:
        return np.zeros((arr.shape[0],), dtype=np.float64)
    if arr.shape[1] >= 7:
        return Rotation.from_quat(arr[:, 3:7]).as_euler("ZYX", degrees=True)[:, 0]
    return arr[:, 3]


def _wrap_deg(value: float) -> float:
    return float((value + 180.0) % 360.0 - 180.0)


def _path_length_xy(xy: np.ndarray) -> float:
    if len(xy) <= 1:
        return 0.0
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def _future_route_state(states: np.ndarray, row_idx: int, *, horizon: int) -> str:
    n = int(len(states))
    if n <= 0:
        return "The route state is unclear from pose history; follow the current instruction carefully."
    idx = max(0, min(int(row_idx), n - 1))
    end = max(idx, min(n - 1, idx + int(horizon)))
    xy = np.asarray(states[:, :2], dtype=np.float64)
    future_xy = xy[idx : end + 1]
    remaining_m = _path_length_xy(xy[idx:])
    future_m = _path_length_xy(future_xy)
    direct_m = float(np.linalg.norm(future_xy[-1] - future_xy[0])) if len(future_xy) > 1 else 0.0
    yaw = _yaw_deg_from_state(states)
    heading_error = 0.0
    if len(future_xy) > 1:
        delta = future_xy[-1] - future_xy[0]
        if float(np.linalg.norm(delta)) > 1e-4:
            route_yaw = float(np.degrees(np.arctan2(delta[1], delta[0])))
            heading_error = abs(_wrap_deg(route_yaw - float(yaw[idx])))
    yaw_change = abs(_wrap_deg(float(yaw[end]) - float(yaw[idx]))) if len(yaw) else 0.0

    if remaining_m <= 0.6:
        return "The agent is in the stop zone; do not keep moving unless the goal is still clearly unreached."
    if remaining_m <= 1.5:
        if future_m > 0.6:
            return "The agent is very close to the goal; slow down and be ready to stop instead of overshooting."
        return "The agent is very close to the goal and only needs a small final adjustment before stopping."
    if remaining_m <= 3.0:
        if heading_error >= 45.0 or yaw_change >= 45.0:
            return "The agent is near the goal but still needs a careful turn to line up with the route."
        return "The agent is near the goal; keep movements short and prepare to stop soon."
    if heading_error >= 90.0:
        return "The agent is facing far away from the local route; turn back toward the route before moving far."
    if heading_error >= 45.0 or yaw_change >= 60.0:
        return "The route is about to turn; reorient first, then continue along the new direction."
    if future_m < 0.25 and remaining_m > 3.0:
        return "The route is not making useful forward progress here; move cautiously and use the scene to recover progress."
    if direct_m > 0.0 and future_m / max(direct_m, 1e-6) >= 1.6:
        return "The upcoming path is curved or indirect; follow the route gradually rather than cutting straight ahead."
    return "The agent is in normal cruising state; continue following the instruction and route."


def _insert_route_state(text: str, route_state: str) -> str:
    if not text or "Route State:" in text:
        return text
    line = f"Route State: {route_state}"
    lines = text.split("\n")
    for i, item in enumerate(lines):
        if item.startswith("Instruction Progress:"):
            return "\n".join([*lines[: i + 1], line, *lines[i + 1 :]]).strip()
    for i, item in enumerate(lines):
        if item.startswith("Action Reasoning:"):
            return "\n".join([*lines[:i], line, *lines[i:]]).strip()
    return f"{text.rstrip()}\n{line}"


def _process_job(job: Job) -> dict[str, Any]:
    try:
        parquet_file = pq.ParquetFile(job.parquet)
        columns = set(parquet_file.schema_arrow.names)
    except Exception as exc:
        return {"file": str(job.parquet), "error": repr(exc), "rows": 0, "changed": 0}
    if job.column not in columns or job.state_column not in columns:
        return {"file": str(job.parquet), "rows": 0, "changed": 0, "missing": True}
    try:
        work_df = pd.read_parquet(job.parquet, columns=[job.column, job.state_column])
    except Exception as exc:
        return {"file": str(job.parquet), "error": repr(exc), "rows": 0, "changed": 0}

    states = np.stack(work_df[job.state_column].to_numpy()).astype(np.float64)
    changed = 0
    examples: list[dict[str, str]] = []
    values = work_df[job.column].tolist()
    for row_idx, value in enumerate(values):
        text = _clean_text(value)
        if not text or "Route State:" in text:
            continue
        route_state = _future_route_state(states, row_idx, horizon=16)
        updated = _insert_route_state(text, route_state)
        if updated != text:
            values[row_idx] = updated
            changed += 1
            if len(examples) < 2:
                examples.append({"before": text, "after": updated})
    if changed and job.apply:
        df = pd.read_parquet(job.parquet)
        df[job.column] = values
        df.to_parquet(job.parquet, index=False)
    return {"file": str(job.parquet), "rows": len(work_df), "changed": changed, "examples": examples}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset-root", type=Path, action="append")
    parser.add_argument("--column", default=DEFAULT_COLUMN)
    parser.add_argument("--state-column", default="observation.state")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-files", type=int, default=None, help="Process only the first N parquet files.")
    parser.add_argument("--apply", action="store_true", help="Rewrite parquet files in place.")
    parser.add_argument("--summary", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    entries = _dataset_entries(args)
    required_columns = {str(args.column), str(args.state_column)}
    usable_entries = [entry for entry in entries if _dataset_has_columns(entry.root, required_columns)]
    jobs = [
        Job(parquet=parquet, column=args.column, state_column=args.state_column, apply=bool(args.apply))
        for entry in usable_entries
        for parquet in _parquet_files(entry.root)
    ]
    if args.max_files is not None:
        jobs = jobs[: max(0, int(args.max_files))]
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        futures = [pool.submit(_process_job, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if done % 1000 == 0:
                changed_so_far = sum(int(item.get("changed", 0)) for item in results)
                print(f"progress files={done}/{len(jobs)} changed={changed_so_far}", flush=True)

    changed = sum(int(item.get("changed", 0)) for item in results)
    rows = sum(int(item.get("rows", 0)) for item in results)
    files_changed = sum(1 for item in results if int(item.get("changed", 0)) > 0)
    errors = [item for item in results if item.get("error")]
    examples = []
    for item in results:
        examples.extend(item.get("examples") or [])
        if len(examples) >= 5:
            examples = examples[:5]
            break
    summary = {
        "apply": bool(args.apply),
        "datasets": len(entries),
        "datasets_with_columns": len(usable_entries),
        "files": len(jobs),
        "files_changed": files_changed,
        "rows": rows,
        "changed": changed,
        "errors": errors[:20],
        "examples": examples,
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
