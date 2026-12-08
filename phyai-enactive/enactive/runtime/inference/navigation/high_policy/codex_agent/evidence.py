from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


def clean_text(value: Any, *, max_chars: int = 512) -> str:
    text = " ".join(str(value or "").split())
    return text[:max_chars]


def clean_string_list(value: Any, *, max_items: int = 32, max_chars: int = 256) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        text = clean_text(item, max_chars=max_chars)
        if text and text not in out:
            out.append(text)
        if len(out) >= max_items:
            break
    return out


def merge_unique(current: list[str], new: list[str], *, max_items: int) -> list[str]:
    out = list(current)
    for item in new:
        if item and item not in out:
            out.append(item)
    return out[-max_items:]


@dataclass
class SegmentEvidence:
    segment_id: int
    instruction: str
    task_mode: str
    history_profile: str
    start_step: int | None
    end_step: int | None
    start_frame_index: int | None
    end_frame_index: int | None
    path_length_xy_m: float
    net_displacement_xy_m: float
    yaw_delta_deg: float
    termination_status: str = ""
    termination_reason: str = ""
    termination_source: str = ""
    termination_action_calls: int | None = None
    termination_metrics: dict[str, Any] = field(default_factory=dict)
    termination_event_id: str = ""
    outcome: str = "unknown"
    observations: list[dict[str, Any]] = field(default_factory=list)
    keyframe_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceNotebook:
    current_location: str = ""
    progress_summary: str = ""
    completed_subgoals: list[str] = field(default_factory=list)
    landmarks: list[str] = field(default_factory=list)
    searched_regions: list[str] = field(default_factory=list)
    candidate_targets: list[str] = field(default_factory=list)
    rejected_hypotheses: list[str] = field(default_factory=list)
    records: list[SegmentEvidence] = field(default_factory=list)
    max_records: int = 24
    max_items: int = 32

    def apply_update(
        self,
        update: dict[str, Any],
        *,
        known_keyframes: set[str],
    ) -> dict[str, Any]:
        self.current_location = clean_text(
            update.get("current_location") or self.current_location,
            max_chars=384,
        )
        self.progress_summary = clean_text(
            update.get("progress_summary") or self.progress_summary,
            max_chars=768,
        )
        for field_name in (
            "completed_subgoals",
            "landmarks",
            "searched_regions",
            "candidate_targets",
            "rejected_hypotheses",
        ):
            new_items = clean_string_list(update.get(field_name), max_items=self.max_items)
            setattr(
                self,
                field_name,
                merge_unique(getattr(self, field_name), new_items, max_items=self.max_items),
            )

        observations: list[dict[str, Any]] = []
        for raw in update.get("observations") or []:
            if not isinstance(raw, dict):
                continue
            claim = clean_text(raw.get("claim"), max_chars=384)
            if not claim:
                continue
            frame_ids = [
                str(frame_id)
                for frame_id in raw.get("keyframe_ids") or []
                if str(frame_id) in known_keyframes
            ][:8]
            try:
                confidence = max(0.0, min(1.0, float(raw.get("confidence", 0.5))))
            except (TypeError, ValueError):
                confidence = 0.5
            observations.append(
                {
                    "claim": claim,
                    "keyframe_ids": frame_ids,
                    "confidence": confidence,
                }
            )
            if len(observations) >= 8:
                break

        outcome = str(update.get("outcome") or "unknown").strip().lower()
        if outcome not in {"progress", "reached", "stalled", "blocked", "unknown"}:
            outcome = "unknown"
        return {
            "outcome": outcome,
            "observations": observations,
            "keyframe_ids": list(
                dict.fromkeys(
                    frame_id
                    for item in observations
                    for frame_id in item.get("keyframe_ids", [])
                )
            ),
        }

    def append_record(self, record: SegmentEvidence) -> None:
        self.records.append(record)
        if len(self.records) > self.max_records:
            self.records = self.records[-self.max_records :]

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_location": self.current_location,
            "progress_summary": self.progress_summary,
            "completed_subgoals": list(self.completed_subgoals),
            "landmarks": list(self.landmarks),
            "searched_regions": list(self.searched_regions),
            "candidate_targets": list(self.candidate_targets),
            "rejected_hypotheses": list(self.rejected_hypotheses),
            "records": [record.to_dict() for record in self.records],
        }

    def prompt_view(self, *, recent_records: int = 8) -> dict[str, Any]:
        payload = self.to_dict()
        payload["records"] = payload["records"][-max(0, int(recent_records)) :]
        return payload

    def load_durable(self, payload: dict[str, Any] | None) -> None:
        if not isinstance(payload, dict):
            return
        self.current_location = clean_text(payload.get("current_location"), max_chars=384)
        self.progress_summary = clean_text(payload.get("progress_summary"), max_chars=768)
        for field_name in (
            "completed_subgoals",
            "landmarks",
            "searched_regions",
            "candidate_targets",
            "rejected_hypotheses",
        ):
            setattr(
                self,
                field_name,
                clean_string_list(payload.get(field_name), max_items=self.max_items),
            )

    def durable_view(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload.pop("records", None)
        return payload


class PersistentNotebookStore:
    def __init__(self, path: str | Path | None):
        self.path = Path(path).expanduser() if path else None
        self._payload: dict[str, Any] | None = None

    def _load(self) -> dict[str, Any]:
        if self._payload is not None:
            return self._payload
        if self.path is None or not self.path.exists():
            self._payload = {}
            return self._payload
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self._payload = raw if isinstance(raw, dict) else {}
        return self._payload

    def get(self, key: str) -> dict[str, Any]:
        value = self._load().get(str(key), {})
        return dict(value) if isinstance(value, dict) else {}

    def put(self, key: str, value: dict[str, Any]) -> None:
        if self.path is None:
            return
        payload = self._load()
        payload[str(key)] = dict(value)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)
