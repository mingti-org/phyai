"""Offline PID targets from a finalized EVTBench collection."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any, Sequence

from .dataset import iter_dagger_records
from .evtbench_replay_teacher import (
    EVTBENCH_REPLAY_TEACHER_LABEL_MODE,
    canonicalize_evtbench_replay_teacher_payload,
)
from .record_io import relative_record
from .utils import to_jsonable


def export_evtbench_labels(
    inputs: Sequence[str | Path], output_root: str | Path, *, decel_zone_m: float = 1.5,
) -> dict[str, Any]:
    """Export PID labels; images and raw rollouts remain in the collection tree.

    Publish after all inputs convert. A failed conversion leaves the previous
    index untouched. Relative image references allow whole-tree relocation.
    """
    if not inputs:
        raise ValueError("At least one finalized EVTBench index is required")
    root = Path(output_root).absolute()
    destination = root / "pid" / "dagger_replay.jsonl"
    root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "records": 0, "decel_zone_m": decel_zone_m,
        "outputs": {"pid": str(destination)},
    }
    with tempfile.TemporaryDirectory(prefix=".export-", dir=root) as temporary:
        staging = Path(temporary)
        index = staging / "pid.jsonl"
        with index.open("w", encoding="utf-8") as stream:
            for source in inputs:
                for record in iter_dagger_records(source, correction_only=False):
                    if record.get("label_source") != EVTBENCH_REPLAY_TEACHER_LABEL_MODE:
                        raise ValueError("EVTBench label export requires EVTBench replay records")
                    payload = record.get("dagger_teacher_rollout")
                    if not isinstance(payload, dict):
                        raise ValueError("Missing dagger_teacher_rollout; collect with raw shadow persistence")
                    chunk, metadata = canonicalize_evtbench_replay_teacher_payload(
                        payload,
                        expected_config_sha256=payload["config_sha256"],
                        expected_episode_id=record["official_episode_id"],
                        expected_source_step=record["native_step"],
                        action_horizon=16,
                        control=record["dynamic_execution_control"],
                        decel_zone_m=decel_zone_m,
                    )
                    row = {
                        **record,
                        "teacher_action_chunk": chunk,
                        "teacher_action_contract": metadata["teacher_action_contract"],
                        "evtbench_label_source": "pid_compute",
                        "evtbench_zero_arc_policy": "preserve_step_deltas",
                    }
                    row.pop("dagger_teacher_rollout")
                    row.pop("dynamic_execution_control")
                    stream.write(json.dumps(
                        to_jsonable(relative_record(row, destination)),
                        ensure_ascii=False, allow_nan=False,
                    ) + "\n")
                    summary["records"] += 1
        if not summary["records"]:
            raise ValueError("No finalized EVTBench records to export")
        destination.parent.mkdir(parents=True, exist_ok=True)
        index.replace(destination)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (staging / "summary.json").replace(root / "summary.json")
    return summary
