"""Committed INSIGHT results; no simulator or model imports."""
from __future__ import annotations

import json
import math
from pathlib import Path

from enactive.runtime.client.policy import episode_end_event_id
from enactive.core.common.policy_protocol import validate_episode_end
from enactive.core.common.episode_scheduler_protocol import atomic_json

SCHEMA = "enactive_insight_result_v1"
METRICS = ("success", "spl", "distance_to_goal", "path_length")


def validate_insight(task, path):
    path = Path(path)
    row = json.loads(path.read_text())
    payload = task["payload"]
    if (row.get("schema") != SCHEMA or row.get("task_key") != task["key"]
            or row.get("episode_id") != payload["episode_id"]
            or row.get("scene_id") != payload["scene_id"]):
        raise ValueError("INSIGHT result task identity mismatch")
    identity = row["identity"]
    if (set(identity) != {"assignment_id", "env_id", "episode_id"}
            or not all(isinstance(value, str) and value for value in identity.values())
            or identity["episode_id"] != payload["episode_id"]
            or ("lease_id" in task and identity["assignment_id"] != task["lease_id"])):
        raise ValueError("INSIGHT result session identity mismatch")
    native = row["native_result"]
    if native["episode_id"] != payload["episode_id"] or native["status"] not in {"passed", "failed"}:
        raise ValueError("INSIGHT attempt has no scored native result")
    if not all(math.isfinite(float(native["metrics"][key])) for key in METRICS):
        raise ValueError("non-finite INSIGHT metrics")
    validate_episode_end(row["session_end_ack"], episode_end_event_id(identity))
    native_dir = path.parent / "native" / payload["episode_id"]
    for name in ("result", "trace"):
        expected = native_dir / f"{name}.json"
        if Path(row["native_paths"][name]).resolve() != expected.resolve():
            raise ValueError("INSIGHT native artifact belongs to another attempt")
        saved = json.loads(expected.read_text())
        if saved.get("episode_id") != payload["episode_id"]:
            raise ValueError("INSIGHT native artifact episode mismatch")
        if name == "result" and saved != native:
            raise ValueError("INSIGHT native result differs from persisted score")
    if not row.get("runtime_attestation") or not row.get("manifest") or not row.get("adapter_descriptor"):
        raise ValueError("INSIGHT result lacks native aggregation metadata")
    return row


def merge_insight_results(paths, output, *, tasks):
    """Merge only confirmed attempts and project the native navigation metrics."""
    output = Path(output)
    expected = {task["key"]: task for task in tasks}
    rows, seen = [], set()
    for path in paths:
        key = json.loads(Path(path).read_text())["task_key"]
        if key not in expected or key in seen:
            raise ValueError("unexpected or duplicate INSIGHT completion")
        row = validate_insight(expected[key], path)
        metrics = row["native_result"]["metrics"]
        rows.append({**row, "success": metrics["success"], "spl": metrics["spl"],
                     "ne": metrics["distance_to_goal"]})
        seen.add(key)
    rows.sort(key=lambda row: (row["scene_id"], row["episode_id"]))
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / ".result.json.tmp"
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))
    temporary.replace(output / "result.json")
    summary = {"count": len(rows), **{key: sum(float(row[key]) for row in rows) / len(rows) if rows else None
                                     for key in ("success", "spl", "ne")}}
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "metrics_summary.json", summary)
    atomic_json(output / "coverage.json", {
        "expected": len(expected), "completed": len(seen),
        "missing": [expected[key]["payload"]["episode_id"] for key in sorted(expected.keys() - seen)],
        "unexpected": [],
    })
    return rows
