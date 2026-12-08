#!/usr/bin/env python3
"""Reuse canonical VLN ``extra.cot2`` sidecar annotations for visual variants.

The script copies JSONL sidecar records from a canonical VLN dataset to other
camera-height/yaw variants only when the target row has the same task index and
frame index. It writes a new sidecar JSONL; it does not modify parquet files.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


COT2_KEY = "extra.cot2"


@dataclass(frozen=True)
class SourceRecord:
    record: dict[str, Any]
    text: str


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = _repo_root() / p
    return p.resolve()


def _dataset_keys(value: Any) -> set[str]:
    text = str(value)
    keys = {text}
    try:
        p = Path(text).expanduser()
        keys.add(p.name)
        keys.add(str(p))
        if p.exists():
            keys.add(str(p.resolve()))
    except Exception:
        pass
    return keys


def _match_dataset(record: dict[str, Any], root: Path) -> bool:
    dataset = record.get("dataset") or record.get("dataset_root") or record.get("dataset_name")
    if dataset is None:
        return True
    return bool(_dataset_keys(dataset) & {root.name, str(root), str(root.resolve())})


def _record_text(record: dict[str, Any]) -> str:
    value = record.get(COT2_KEY)
    if value is None:
        value = record.get("text")
    return str(value or "").strip()


def _load_source(path: Path, *, root: Path) -> dict[tuple[int, int, int], SourceRecord]:
    records: dict[tuple[int, int, int], SourceRecord] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            if not _match_dataset(record, root):
                continue
            task_index = record.get("task_index")
            frame_index = record.get("frame_index")
            episode_index = record.get("episode_index")
            text = _record_text(record)
            if episode_index is None or task_index is None or frame_index is None or not text:
                continue
            records[(int(episode_index), int(task_index), int(frame_index))] = SourceRecord(record=record, text=text)
    return records


def _parquet_files(root: Path) -> list[Path]:
    return sorted((root / "data").glob("chunk-*/*.parquet"))


def _copy_record(source: SourceRecord, *, target_root: Path, parquet: Path, row_idx: int, row: pd.Series) -> dict[str, Any]:
    record = dict(source.record)
    record["dataset"] = str(target_root)
    record["dataset_name"] = target_root.name
    record["file"] = str(parquet.relative_to(target_root / "data"))
    record["relative_file"] = str(Path("data") / parquet.relative_to(target_root / "data"))
    record["episode_index"] = int(row["episode_index"]) if "episode_index" in row else record.get("episode_index")
    record["frame_index"] = int(row["frame_index"])
    record["row_index"] = int(row_idx)
    record["task_index"] = int(row["task_index"])
    record["annotation_source"] = "reused_vln_canonical"
    record["source_dataset"] = source.record.get("dataset")
    record["source_file"] = source.record.get("relative_file") or source.record.get("file")
    record["source_row_index"] = source.record.get("row_index")
    record["source_frame_index"] = source.record.get("frame_index")
    record["source_task_index"] = source.record.get("task_index")
    record[COT2_KEY] = source.text
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-sidecar", type=Path, required=True)
    parser.add_argument("--target-root", type=Path, action="append", required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--max-files-per-target", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = _resolve(args.source_root)
    source_sidecar = _resolve(args.source_sidecar)
    source = _load_source(source_sidecar, root=source_root)
    if not source:
        raise ValueError(f"no reusable source records found in {source_sidecar} for {source_root}")

    output_path = _resolve(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "source_root": str(source_root),
        "source_sidecar": str(source_sidecar),
        "source_records": len(source),
        "target_roots": [],
        "written_records": 0,
        "unmatched_rows": 0,
        "files": 0,
        "rows": 0,
    }

    with output_path.open("w", encoding="utf-8") as out:
        for raw_target in args.target_root:
            target_root = _resolve(raw_target)
            target_report = {
                "target_root": str(target_root),
                "files": 0,
                "rows": 0,
                "written_records": 0,
                "unmatched_rows": 0,
            }
            files = _parquet_files(target_root)
            if args.max_files_per_target is not None:
                files = files[: max(0, int(args.max_files_per_target))]
            for parquet in files:
                df = pd.read_parquet(parquet, columns=["episode_index", "task_index", "frame_index"])
                target_report["files"] += 1
                target_report["rows"] += int(len(df))
                for row_idx, row in df.iterrows():
                    key = (int(row["episode_index"]), int(row["task_index"]), int(row["frame_index"]))
                    source_record = source.get(key)
                    if source_record is None:
                        continue
                    record = _copy_record(source_record, target_root=target_root, parquet=parquet, row_idx=int(row_idx), row=row)
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    target_report["written_records"] += 1
            target_report["unmatched_rows"] = max(0, len(source) - int(target_report["written_records"]))
            report["target_roots"].append(target_report)
            report["files"] += int(target_report["files"])
            report["rows"] += int(target_report["rows"])
            report["written_records"] += int(target_report["written_records"])
            report["unmatched_rows"] += int(target_report["unmatched_rows"])

    report["output_jsonl"] = str(output_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.report is not None:
        report_path = _resolve(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
