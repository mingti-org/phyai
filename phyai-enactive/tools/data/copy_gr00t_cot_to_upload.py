#!/usr/bin/env python3
"""Copy frame-level ``extra.cot`` from gr00t VLN-CE datasets to upload variants.

The source config is expected to contain one gr00t dataset per VLN source
family, e.g. ``VLN-CE-r2r`` / ``VLN-CE-rxr`` / ``VLN-CE-scalevln``.  The target
config may contain several upload variants for each family, e.g.
``125cm_30deg/VLN-CE-r2r``.  Mapping is by dataset directory basename.

By default this is a dry run.  Pass ``--apply`` to rewrite target parquet files.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


DEFAULT_SOURCE_CONFIG = Path("scripts/configs/data/gr00t__ce_r2r_rxr_scalevln__h16.yaml")
DEFAULT_TARGET_CONFIG = Path("scripts/configs/data/enactive__upload_all_vln_ce__h16.yaml")
DEFAULT_COLUMN = "extra.cot"
ALIGNMENT_COLUMNS = ("frame_index",)


@dataclass(frozen=True)
class DatasetEntry:
    path: Path
    name: str
    raw: dict[str, Any]


@dataclass(frozen=True)
class CopyJob:
    source_file: Path
    target_file: Path
    column: str
    overwrite: bool
    apply: bool


@dataclass(frozen=True)
class EpisodeDescriptor:
    file: Path
    length: int
    task_key: str


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(path: str | Path, *, base_dir: Path) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = base_dir / p
    return p.resolve()


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not contain a YAML mapping")
    return data


def _dataset_entries(config_path: Path) -> list[DatasetEntry]:
    config = _load_yaml(config_path)
    datasets = config.get("datasets")
    if not isinstance(datasets, list):
        raise ValueError(f"{config_path} has no datasets list")
    base_dir = _repo_root()
    entries: list[DatasetEntry] = []
    for item in datasets:
        if not isinstance(item, dict) or not item.get("path"):
            continue
        path = _resolve_path(item["path"], base_dir=base_dir)
        entries.append(DatasetEntry(path=path, name=path.name, raw=item))
    return entries


def _parquet_files(root: Path) -> list[Path]:
    data_root = root / "data"
    if not data_root.exists():
        raise FileNotFoundError(f"missing data directory: {data_root}")
    return sorted(data_root.glob("chunk-*/*.parquet"))


def _normalize_task(raw: Any) -> str:
    text = str(raw or "").strip()
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except Exception:
            payload = None
        if isinstance(payload, dict) and payload.get("task") is not None:
            text = str(payload.get("task") or "")
    return re.sub(r"\s+", " ", text.strip())


def _load_tasks(root: Path) -> dict[int, str]:
    tasks_path = root / "meta" / "tasks.jsonl"
    if not tasks_path.exists():
        raise FileNotFoundError(f"missing tasks metadata: {tasks_path}")
    tasks: dict[int, str] = {}
    with tasks_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            tasks[int(row["task_index"])] = _normalize_task(row.get("task", ""))
    return tasks


def _read_episode_descriptor(root: Path, file_path: Path, tasks: dict[int, str]) -> EpisodeDescriptor:
    frame = pd.read_parquet(file_path, columns=["task_index"])
    task_index = int(frame["task_index"].iloc[0])
    task_key = tasks.get(task_index)
    if not task_key:
        raise KeyError(f"task_index={task_index} from {file_path} not found in {root / 'meta/tasks.jsonl'}")
    return EpisodeDescriptor(file=file_path, length=int(len(frame)), task_key=task_key)


def _source_manifest(root: Path) -> dict[tuple[str, int], list[Path]]:
    tasks = _load_tasks(root)
    grouped: dict[tuple[str, int], list[Path]] = defaultdict(list)
    for file_path in _parquet_files(root):
        desc = _read_episode_descriptor(root, file_path, tasks)
        grouped[(desc.task_key, desc.length)].append(desc.file)
    return {key: sorted(paths) for key, paths in grouped.items()}


def _target_jobs(
    source_manifest: dict[tuple[str, int], list[Path]],
    target_root: Path,
    *,
    column: str,
    overwrite: bool,
    apply: bool,
    max_files: int | None,
) -> list[CopyJob]:
    target_tasks = _load_tasks(target_root)
    target_files = _parquet_files(target_root)
    if max_files is not None:
        target_files = target_files[: max(0, int(max_files))]
    jobs: list[CopyJob] = []
    occurrence_by_key: dict[tuple[str, int], int] = defaultdict(int)
    for target_file in target_files:
        desc = _read_episode_descriptor(target_root, target_file, target_tasks)
        key = (desc.task_key, desc.length)
        occurrence = occurrence_by_key[key]
        occurrence_by_key[key] += 1
        candidates = source_manifest.get(key)
        if not candidates:
            raise FileNotFoundError(
                f"target episode has no matching source task/length: "
                f"{target_file} task={desc.task_key[:120]!r} length={desc.length}"
            )
        if occurrence >= len(candidates):
            raise IndexError(
                f"target episode occurrence exceeds source candidates for {target_file}: "
                f"key task={desc.task_key[:120]!r} length={desc.length} "
                f"occurrence={occurrence} source_candidates={len(candidates)}"
            )
        source_file = candidates[occurrence]
        jobs.append(
            CopyJob(
                source_file=source_file,
                target_file=target_file,
                column=column,
                overwrite=overwrite,
                apply=apply,
            )
        )
    return jobs


def _copy_one(job: CopyJob) -> dict[str, Any]:
    source = pd.read_parquet(job.source_file, columns=[job.column])
    target = pd.read_parquet(job.target_file)

    if job.column not in source.columns:
        raise KeyError(f"{job.column!r} missing from {job.source_file}")
    if len(source) != len(target):
        raise ValueError(
            f"row count mismatch for {job.target_file}: source={len(source)} target={len(target)}"
        )
    for key in ALIGNMENT_COLUMNS:
        if key in target.columns:
            source_key = pd.read_parquet(job.source_file, columns=[key])
            if key not in source_key.columns:
                raise KeyError(f"alignment key {key!r} missing from {job.source_file}")
            if not source_key[key].reset_index(drop=True).equals(target[key].reset_index(drop=True)):
                raise ValueError(
                    f"alignment key {key!r} mismatch for {job.target_file} "
                    f"from source {job.source_file}"
                )

    existed = job.column in target.columns
    source_values = source[job.column].fillna("").astype(str).reset_index(drop=True)
    target_matches_source_before = False
    mismatched_before = int(len(target))
    if existed:
        target_values_before = target[job.column].fillna("").astype(str).reset_index(drop=True)
        matches = source_values.eq(target_values_before)
        target_matches_source_before = bool(matches.all())
        mismatched_before = int((~matches).sum())

    if existed and not job.overwrite:
        nonempty = int(target[job.column].map(lambda x: isinstance(x, str) and bool(x.strip())).sum())
        return {
            "file": str(job.target_file),
            "rows": int(len(target)),
            "written": False,
            "existed": True,
            "source_nonempty": int(source[job.column].map(lambda x: isinstance(x, str) and bool(x.strip())).sum()),
            "target_nonempty": nonempty,
            "target_matches_source_before": target_matches_source_before,
            "mismatched_before": mismatched_before,
            "verified_after": target_matches_source_before,
            "mismatched_after": mismatched_before,
        }

    source_nonempty = int(source_values.map(lambda x: bool(x.strip())).sum())
    target[job.column] = source_values
    if job.apply:
        target.to_parquet(job.target_file, index=False)
        written = pd.read_parquet(job.target_file, columns=[job.column])
        written_values = written[job.column].fillna("").astype(str).reset_index(drop=True)
        after_matches = source_values.eq(written_values)
        verified_after = bool(after_matches.all())
        mismatched_after = int((~after_matches).sum())
        if not verified_after:
            raise ValueError(
                f"post-write verification failed for {job.target_file}: "
                f"{mismatched_after} rows differ"
            )
    else:
        verified_after = True
        mismatched_after = 0

    return {
        "file": str(job.target_file),
        "rows": int(len(target)),
        "written": bool(job.apply),
        "existed": bool(existed),
        "source_nonempty": source_nonempty,
        "target_nonempty": source_nonempty,
        "target_matches_source_before": target_matches_source_before,
        "mismatched_before": mismatched_before,
        "verified_after": verified_after,
        "mismatched_after": mismatched_after,
    }


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")


def _update_metadata(root: Path, *, column: str, apply: bool) -> dict[str, Any]:
    meta = root / "meta"
    info_path = meta / "info.json"
    modality_path = meta / "modality.json"

    info = _load_json(info_path)
    features = info.setdefault("features", {})
    info_changed = column not in features
    if info_changed:
        features[column] = {"dtype": "string", "shape": [1], "names": None}

    modality = _load_json(modality_path)
    extra = modality.get("extra")
    if not isinstance(extra, list):
        extra = []
    modality_changed = column not in extra
    if modality_changed:
        extra.append(column)
        modality["extra"] = extra

    if apply:
        if info_changed:
            _write_json(info_path, info)
        if modality_changed:
            _write_json(modality_path, modality)

    return {
        "dataset": str(root),
        "info_changed": bool(info_changed),
        "modality_changed": bool(modality_changed),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, default=DEFAULT_SOURCE_CONFIG)
    parser.add_argument("--target-config", type=Path, default=DEFAULT_TARGET_CONFIG)
    parser.add_argument("--column", default=DEFAULT_COLUMN)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--max-files-per-dataset",
        type=int,
        default=None,
        help="Process only the first N parquet files per matched target dataset; useful for smoke tests.",
    )
    parser.add_argument("--apply", action="store_true", help="Rewrite target parquet files and metadata.")
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Skip target parquet files where the column already exists.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON report path. Defaults to stdout only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = _repo_root()
    source_config = _resolve_path(args.source_config, base_dir=repo)
    target_config = _resolve_path(args.target_config, base_dir=repo)

    source_entries = _dataset_entries(source_config)
    target_entries = _dataset_entries(target_config)
    source_by_name = {entry.name: entry for entry in source_entries}
    manifests_by_name = {entry.name: _source_manifest(entry.path) for entry in source_entries}
    duplicate_names = sorted(
        name for name in source_by_name if sum(1 for entry in source_entries if entry.name == name) > 1
    )
    if duplicate_names:
        raise ValueError(f"source config has duplicate dataset basenames: {duplicate_names}")

    jobs: list[CopyJob] = []
    mappings: list[dict[str, Any]] = []
    for target in target_entries:
        source = source_by_name.get(target.name)
        if source is None:
            mappings.append({"target": str(target.path), "source": None, "status": "skipped_no_source"})
            continue
        target_jobs = _target_jobs(
            manifests_by_name[source.name],
            target.path,
            column=str(args.column),
            overwrite=not bool(args.no_overwrite),
            apply=bool(args.apply),
            max_files=args.max_files_per_dataset,
        )
        jobs.extend(target_jobs)
        mappings.append(
            {
                "target": str(target.path),
                "source": str(source.path),
                "status": "matched",
                "files": len(target_jobs),
            }
        )

    if not jobs:
        raise RuntimeError("no parquet copy jobs were created")

    aggregate = {
        "files": 0,
        "rows": 0,
        "source_nonempty": 0,
        "target_nonempty": 0,
        "written_files": 0,
        "existing_column_files": 0,
        "mismatched_before": 0,
        "mismatched_after": 0,
        "verified_files": 0,
    }

    def add_result(row: dict[str, Any]) -> None:
        aggregate["files"] += 1
        aggregate["rows"] += int(row["rows"])
        aggregate["source_nonempty"] += int(row["source_nonempty"])
        aggregate["target_nonempty"] += int(row["target_nonempty"])
        aggregate["written_files"] += int(bool(row["written"]))
        aggregate["existing_column_files"] += int(bool(row["existed"]))
        aggregate["mismatched_before"] += int(row["mismatched_before"])
        aggregate["mismatched_after"] += int(row["mismatched_after"])
        aggregate["verified_files"] += int(bool(row["verified_after"]))

    max_workers = max(1, int(args.workers))
    if max_workers == 1:
        for job in jobs:
            add_result(_copy_one(job))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            pending = set()
            job_iter = iter(jobs)
            max_pending = max_workers * 4

            def submit_more() -> None:
                while len(pending) < max_pending:
                    try:
                        job = next(job_iter)
                    except StopIteration:
                        break
                    pending.add(pool.submit(_copy_one, job))

            submit_more()
            while pending:
                for future in as_completed(pending):
                    pending.remove(future)
                    add_result(future.result())
                    submit_more()
                    break

    metadata_results = [
        _update_metadata(target.path, column=str(args.column), apply=bool(args.apply))
        for target in target_entries
        if target.name in source_by_name
    ]

    report = {
        "apply": bool(args.apply),
        "source_config": str(source_config),
        "target_config": str(target_config),
        "column": str(args.column),
        "max_files_per_dataset": args.max_files_per_dataset,
        "mappings": mappings,
        **aggregate,
        "metadata": metadata_results,
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.report is not None:
        report_path = _resolve_path(args.report, base_dir=repo)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(report_path, report)


if __name__ == "__main__":
    main()
