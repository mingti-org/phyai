"""Thread-safe append-only objective evidence ledger (L0)."""

from __future__ import annotations

import threading
import time
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from pydantic import BaseModel, ConfigDict, Field

from .actions import ExecutionReceipt

NUMBERS = (
    "cycle",
    "along_axis_mm",
    "lateral_drift_mm",
    "turned_deg",
    "peak_force_n",
    "peak_torque_nm",
)


class Evidence(BaseModel):
    """One immutable objective event recorded by code (never fabricated by a model)."""

    model_config = ConfigDict(extra="forbid")

    t: float
    subgoal: str = ""
    kind: Literal["cycle", "supervision", "alert", "verdict", "plan", "note"]
    text: str
    data: Dict[str, Any] = Field(default_factory=dict)


def _trim(text: str, limit: int) -> str:
    cleaned = " ".join(str(text or "").split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1] + "…"


def _format_numbers(data: Mapping[str, Any]) -> str:
    parts = [
        f"{key}={float(data[key]):g}"
        for key in NUMBERS
        if isinstance(data.get(key), (int, float))
        and not isinstance(data.get(key), bool)
    ]
    return f" ({', '.join(parts)})" if parts else ""


def _summarize_receipts(
    receipts: Sequence[ExecutionReceipt],
) -> Tuple[str, Dict[str, Any]]:
    if not receipts:
        return "no actions executed", {}
    along = round(sum(r.along_axis_mm for r in receipts), 1)
    lateral = round(sum(abs(r.lateral_drift_mm) for r in receipts), 1)
    turned = round(sum(r.turned_deg for r in receipts), 1)
    forces = [r.peak_force_n for r in receipts if r.peak_force_n is not None]
    torques = [r.peak_torque_nm for r in receipts if r.peak_torque_nm is not None]
    last = receipts[-1]
    data: Dict[str, Any] = {
        "along_axis_mm": along,
        "lateral_drift_mm": lateral,
        "turned_deg": turned,
        "outcome": last.outcome,
        "stop_reason": last.stop_reason,
        "receipts": [r.as_dict() for r in receipts],
    }
    if forces:
        data["peak_force_n"] = round(max(forces), 3)
    if torques:
        data["peak_torque_nm"] = round(max(torques), 4)
    labels = ", ".join(r.label for r in receipts)
    text = f"{labels} -> outcome={last.outcome} ({last.stop_reason})"
    return text, data


class EvidenceLog:
    """Thread-safe append-only ledger with summarizer snapshot filtering (zero note feedback)."""

    def __init__(self, rows: Optional[Iterable[Evidence]] = None) -> None:
        self._lock = threading.RLock()
        self._rows: List[Evidence] = list(rows or [])

    @property
    def rows(self) -> List[Evidence]:
        with self._lock:
            return list(self._rows)

    def record(
        self,
        kind: Literal["cycle", "supervision", "alert", "verdict", "plan", "note"],
        subgoal: str,
        text: str,
        data: Optional[Mapping[str, Any]] = None,
        t: Optional[float] = None,
    ) -> Evidence:
        row = Evidence(
            t=float(time.time() if t is None else t),
            subgoal=subgoal or "",
            kind=kind,
            text=_trim(text, 400),
            data=dict(data or {}),
        )
        with self._lock:
            self._rows.append(row)
        return row

    def from_execution_event(
        self,
        subgoal_name: str,
        cycle_index: int,
        receipts: Sequence[ExecutionReceipt],
        *,
        done: bool = False,
        assessment: str = "",
        error: str = "",
    ) -> Evidence:
        summary, data = _summarize_receipts(receipts)
        data["cycle"] = int(cycle_index)
        data["done"] = bool(done)
        if assessment:
            data["assessment"] = _trim(assessment, 160)
        if error:
            data["error"] = _trim(error, 160)
        prefix = f"cycle {cycle_index}: "
        if done:
            body = (
                f"executor reported done ({_trim(assessment, 120)})"
                if assessment
                else "executor reported done"
            )
        elif error:
            body = f"error: {_trim(error, 140)}"
        else:
            body = summary
        return self.record("cycle", subgoal_name, prefix + body, data)

    def snapshot_for_summarizer(self) -> List[Evidence]:
        """Return an atomic copy excluding 'note' rows to prevent self-feedback loops (P1-1)."""
        with self._lock:
            return [row for row in self._rows if row.kind != "note"]

    def render(self, rows: Optional[Iterable[Evidence]] = None) -> str:
        with self._lock:
            chosen = list(self._rows) if rows is None else list(rows)
        return "\n".join(
            f"[{r.kind}] {r.subgoal or 'plan'}: {r.text}{_format_numbers(r.data)}"
            for r in chosen
        )

    def as_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {"rows": [r.model_dump() for r in self._rows]}
