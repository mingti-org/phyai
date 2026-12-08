from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from enactive.data.vla import append_trajectory_replay_source, read_dataset_config
from .record_io import iter_records, relative_record, validate_record_index_receipt


def resolve_dagger_jsonl(path: str | Path, *, exclude: str | Path | None = None) -> Path:
    """Resolve an explicit index or discover one while skipping the destination."""
    p = Path(path)
    if p.is_file():
        return p
    excluded = Path(exclude).resolve() if exclude is not None else None
    candidates = [
        p / "merged" / "mixed_samples.jsonl",
        p / "merged" / "corrections_only.jsonl",
        p / "records" / "all_samples.jsonl",
        p / "all_samples.jsonl",
        p / "dagger_samples" / "records" / "all_samples.jsonl",
        p / "dagger_samples" / "all_samples.jsonl",
    ]
    candidates.extend(sorted(p.glob("shard*/enactive_server_snapshots/dagger_samples/records/all_samples.jsonl")))
    candidates.extend(sorted(p.glob("shard*/enactive_server_snapshots/dagger_samples/all_samples.jsonl")))
    candidates.extend(
        sorted(
            p.glob(
                "workers/run_*/gpu_*/worker_*/enactive_server_snapshots/"
                "dagger_samples/records/all_samples.jsonl"
            )
        )
    )
    candidates.extend(
        sorted(
            p.glob(
                "workers/run_*/gpu_*/worker_*/dagger_samples/records/all_samples.jsonl"
            )
        )
    )
    for candidate in candidates:
        if candidate.is_file() and (excluded is None or candidate.resolve() != excluded):
            return candidate
    raise FileNotFoundError(f"Could not resolve DAgger JSONL under {path}")


def discover_dagger_record_files(
    roots: Iterable[str | Path],
    *,
    exclude: str | Path | None = None,
) -> list[Path]:
    """Find raw worker/session JSONL files below canonical DAgger roots."""

    excluded = Path(exclude).resolve() if exclude is not None else None
    results: set[Path] = set()
    for value in roots:
        root = Path(value)
        if not root.is_dir():
            continue
        for path in root.rglob("all_samples.jsonl"):
            resolved = path.resolve()
            if resolved == excluded:
                continue
            if "dagger_samples" not in resolved.parts:
                continue
            if path.parent.name == "records":
                continue
            results.add(resolved)
    return sorted(results)


def is_correction_record(rec: dict[str, Any]) -> bool:
    return float(rec.get("correction_weight", 0.0) or 0.0) > 0.0


def has_positive_loss(rec: dict[str, Any]) -> bool:
    weights = rec.get("loss_weights")
    if not isinstance(weights, (list, tuple)):
        return False
    try:
        return any(float(weight) > 0.0 for weight in weights)
    except (TypeError, ValueError):
        return False


def supervised_steps(rec: dict[str, Any]) -> int:
    weights = rec.get("loss_weights")
    if not isinstance(weights, (list, tuple)):
        return 0
    try:
        return sum(1 for weight in weights if float(weight) > 0.0)
    except (TypeError, ValueError):
        return 0


def record_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    return (
        rec.get("episode_id"),
        rec.get("scene_id"),
        rec.get("step_id"),
        rec.get("image_path"),
        rec.get("failure_type"),
        tuple(rec.get("teacher_actions_discrete") or []),
    )


def request_record_key(rec: dict[str, Any]) -> tuple[str, str, str, str] | None:
    identity = tuple(
        str(rec.get(name) or "").strip()
        for name in ("assignment_id", "env_id", "episode_id", "request_id")
    )
    return identity if all(identity) else None


def episode_record_key(rec: dict[str, Any]) -> tuple[str, str]:
    scene = Path(str(rec.get("scene_id") or "")).stem
    episode = str(rec.get("episode_id") or "").strip()
    return scene, episode


@dataclass
class DaggerInspectResult:
    path: str
    total: int
    corrections: int
    zero_weight: int
    missing_images: int
    missing_understander_images: int
    by_failure_type: dict[str, int]
    by_label_source: dict[str, int]
    by_dagger_mode: dict[str, int]
    supervised_steps_total: int
    supervised_steps_mean: float

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def inspect_records(path: str | Path, *, check_images: bool = True) -> DaggerInspectResult:
    jsonl = resolve_dagger_jsonl(path)
    total = 0
    corrections = 0
    zero_weight = 0
    missing_images = 0
    missing_understander = 0
    supervised_total = 0
    by_failure = Counter()
    by_source = Counter()
    by_mode = Counter()
    for rec in iter_records(jsonl):
        total += 1
        corr = is_correction_record(rec)
        corrections += int(corr)
        steps = supervised_steps(rec)
        supervised_total += steps
        zero_weight += int(steps == 0)
        by_failure[str(rec.get("failure_type", "unknown"))] += 1
        by_source[str(rec.get("label_source", "unknown"))] += 1
        by_mode[str(rec.get("dagger_mode", "unknown"))] += 1
        if check_images:
            current_paths = set((rec.get("current_view_image_paths") or {}).values())
            if rec.get("image_path"):
                current_paths.add(rec["image_path"])
            missing_images += sum(not Path(path).is_file() for path in current_paths)
            for understander_path in rec.get("understander_image_paths") or []:
                if understander_path and not Path(understander_path).is_file():
                    missing_understander += 1
    return DaggerInspectResult(
        path=str(jsonl),
        total=total,
        corrections=corrections,
        zero_weight=zero_weight,
        missing_images=missing_images,
        missing_understander_images=missing_understander,
        by_failure_type=dict(by_failure),
        by_label_source=dict(by_source),
        by_dagger_mode=dict(by_mode),
        supervised_steps_total=supervised_total,
        supervised_steps_mean=(supervised_total / total) if total else 0.0,
    )


def merge_records(
    inputs: list[str | Path],
    output: str | Path,
    *,
    correction_only: bool = False,
    sample_window_size: int | None = None,
    balance_by_failure_type: bool = False,
    seed: int = 42,
    min_corrections: int = 0,
    keep_latest_request: bool = False,
    allowed_episode_keys: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    seen = set()
    request_positions: dict[tuple[str, str, str, str], int] = {}
    out = Path(output)
    input_files = [resolve_dagger_jsonl(source, exclude=out) for source in inputs]
    total_seen = 0
    rejected_by_episode_terminal = 0
    for path in input_files:
        for rec in iter_records(path):
            total_seen += 1
            if (
                allowed_episode_keys is not None
                and episode_record_key(rec) not in allowed_episode_keys
            ):
                rejected_by_episode_terminal += 1
                continue
            request_key = request_record_key(rec) if keep_latest_request else None
            if request_key is not None:
                prior_position = request_positions.get(request_key)
                if prior_position is None:
                    request_positions[request_key] = len(records)
                    records.append(rec)
                else:
                    records[prior_position] = rec
                continue
            key = record_key(rec)
            if key in seen:
                continue
            seen.add(key)
            records.append(rec)

    records = [
        rec
        for rec in records
        if has_positive_loss(rec)
        and (not correction_only or is_correction_record(rec))
    ]

    if sample_window_size is not None and sample_window_size > 0 and len(records) > sample_window_size:
        records = records[-sample_window_size:]

    if balance_by_failure_type and records:
        rng = random.Random(seed)
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in records:
            buckets[str(rec.get("failure_type", "unknown"))].append(rec)
        target = max(len(v) for v in buckets.values())
        balanced = []
        for bucket in buckets.values():
            if not bucket:
                continue
            balanced.extend(bucket)
            if len(bucket) < target:
                balanced.extend(rng.choices(bucket, k=target - len(bucket)))
        rng.shuffle(balanced)
        records = balanced

    corrections = sum(1 for rec in records if is_correction_record(rec))
    if min_corrections and corrections < min_corrections:
        raise ValueError(f"Only {corrections} corrections, below required {min_corrections}.")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(relative_record(rec, out), ensure_ascii=False) + "\n")

    summary = {
        "input_files": [str(p) for p in input_files],
        "total_seen": total_seen,
        "kept": len(records),
        "corrections": corrections,
        "output": str(out),
        "correction_only": correction_only,
        "sample_window_size": sample_window_size,
        "balance_by_failure_type": balance_by_failure_type,
        "rejected_by_episode_terminal": rejected_by_episode_terminal,
        "by_failure_type": dict(Counter(str(r.get("failure_type", "unknown")) for r in records)),
    }
    if keep_latest_request:
        summary["keep_latest_request"] = True
    with open(out.with_suffix(out.suffix + ".summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def finalize_dagger_sessions(dagger_root: str | Path) -> dict[str, Any] | None:
    """Publish one trainable replay after a multi-session lifecycle succeeds."""

    root = Path(dagger_root)
    destination = root / "all_samples.jsonl"
    inputs = discover_dagger_record_files([root], exclude=destination)
    if not inputs:
        return None
    inputs.sort(key=lambda path: (path.stat().st_mtime_ns, str(path)))
    return merge_records(
        inputs,
        destination,
        correction_only=False,
        keep_latest_request=True,
    )


def committed_episode_index(row: dict[str, Any]) -> Path | None:
    """Read the native terminal receipt, never discover arbitrary attempt folders."""
    terminal = row.get("server_episode_end")
    if not isinstance(terminal, dict):
        raise ValueError("DAgger episode has no policy completion receipt")
    if terminal.get("no_policy_session") is True:
        if (row.get("termination_kind") not in {
                "accepted_teacher_unavailable", "accepted_teacher_precision_limited"}
                or terminal.get("status") != "not_started"):
            raise ValueError("Only a controlled teacher abort before the first request can end without a policy session")
        return None
    if terminal.get("status") != "success" or terminal.get("ok") is False:
        raise ValueError("DAgger policy session did not finish successfully")
    return validate_record_index_receipt(terminal.get("dagger_receipt"))


def merge_scheduled_dagger_records(result_paths: Iterable[Path], output: str | Path) -> dict[str, Any]:
    """Publish trainable records only from the scheduler's completed attempts."""
    inputs = []
    for path in result_paths:
        index = committed_episode_index(json.loads(Path(path).read_text()))
        if index is not None:
            inputs.append(index)
    if len(inputs) != len(set(inputs)):
        raise ValueError("Two completed DAgger episodes reference the same session index")
    return merge_records(inputs, Path(output) / "dagger_samples" / "all_samples.jsonl",
                         correction_only=False, keep_latest_request=True)


def build_dagger_data_config(
    *,
    base_data_config: str | Path,
    dagger_jsonl: str | Path,
    output: str | Path,
    correction_only: bool = True,
    exclude_base_trajectory: bool = False,
) -> Path:
    data = read_dataset_config(base_data_config)
    data = append_trajectory_replay_source(
        data,
        path=dagger_jsonl,
        correction_only=correction_only,
        exclude_base_trajectory=exclude_base_trajectory,
    )
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def promote_best_checkpoint(src: str | Path, dst: str | Path) -> None:
    dst_path = Path(dst)
    if dst_path.exists() or dst_path.is_symlink():
        dst_path.unlink()
    try:
        dst_path.symlink_to(Path(src), target_is_directory=True)
    except OSError:
        shutil.copytree(src, dst_path)
