"""Outcome recording helpers shared by online RL backends."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any


class OutcomeRecorder:
    """Append raw backend outcomes to JSONL for reward/debug audits."""

    def __init__(self, path: str | Path, *, layout: str = "task_jsonl") -> None:
        self.root = Path(path)
        self.layout = str(layout).strip().lower() or "task_jsonl"
        if self.layout not in {"task_jsonl", "flat_jsonl"}:
            raise ValueError("outcome log layout must be task_jsonl or flat_jsonl")
        if self.layout == "flat_jsonl":
            self.root = self.root if self.root.suffix == ".jsonl" else self.root / "all.jsonl"
            self.root.parent.mkdir(parents=True, exist_ok=True)
        else:
            self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root
        self._lock = threading.Lock()

    def path_for(self, outcome: dict[str, Any]) -> Path:
        if self.layout == "flat_jsonl":
            return self.root
        task_type = _safe_path_component(str(outcome.get("task_type", "unknown") or "unknown"))
        task_id = _safe_path_component(str(outcome.get("task_id", "unknown") or "unknown"))
        return self.root / task_type / f"{task_id}.jsonl"

    def write_many(self, outcomes: list[dict[str, Any]]) -> None:
        rows = [outcome for outcome in outcomes if outcome]
        if not rows:
            return
        with self._lock:
            handles = {}
            try:
                for outcome in rows:
                    path = self.path_for(outcome)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    handle = handles.get(path)
                    if handle is None:
                        handle = path.open("a", encoding="utf-8")
                        handles[path] = handle
                    handle.write(json.dumps(outcome, ensure_ascii=False, sort_keys=True))
                    handle.write("\n")
            finally:
                for handle in handles.values():
                    handle.close()


def _safe_path_component(value: str) -> str:
    cleaned = "".join(
        char if char.isalnum() or char in {"-", "_", "."} else "_"
        for char in value.strip()
    ).strip("._")
    return cleaned or "unknown"


__all__ = ["OutcomeRecorder"]
