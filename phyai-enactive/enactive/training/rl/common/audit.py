"""Run-scoped JSONL audit helpers for Enactive RL validation."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from omegaconf import OmegaConf
except ImportError:  # pragma: no cover - OmegaConf is present in RL validation envs.
    OmegaConf = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover - RL validation env always has torch.
    torch = None  # type: ignore[assignment]


class RLAuditLogger:
    """Append compact JSONL audit rows for one Enactive RL run."""

    def __init__(
        self,
        path: str | Path,
        *,
        run_stamp: str = "",
        component: str = "",
        rank: int | None = None,
    ) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_stamp = str(run_stamp)
        self.component = str(component)
        self.rank = rank
        self._lock = threading.Lock()

    @classmethod
    def from_run_metadata(
        cls,
        run_metadata: Any,
        *,
        component: str,
        rank: int | None = None,
    ) -> "RLAuditLogger | None":
        metadata = _metadata_to_dict(run_metadata)
        audit_path = str(metadata.get("audit_log_path", "")).strip()
        if not audit_path:
            run_output_dir = str(metadata.get("run_output_dir", "")).strip()
            if run_output_dir:
                audit_path = str(Path(run_output_dir) / "audit.jsonl")
        if not audit_path:
            return None
        return cls(
            audit_path,
            run_stamp=str(metadata.get("run_stamp", "")),
            component=component,
            rank=rank,
        )

    def record(self, event: str, **payload: Any) -> None:
        row = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event": str(event),
            "run_stamp": self.run_stamp,
            "component": self.component,
            **payload,
        }
        if self.rank is not None:
            row["rank"] = int(self.rank)
        line = json.dumps(_jsonable(row), ensure_ascii=False, sort_keys=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.write("\n")


def summarize_tensor(value: Any) -> dict[str, Any]:
    if value is None:
        return {"shape": [], "numel": 0, "nan_count": 0, "finite_count": 0}
    if torch is not None and isinstance(value, torch.Tensor):
        tensor = value.detach().float().cpu()
    else:
        tensor = torch.as_tensor(value, dtype=torch.float32) if torch is not None else None
    if tensor is None:
        return {"shape": [], "numel": 0, "nan_count": 0, "finite_count": 0}
    flat = tensor.reshape(-1)
    finite = torch.isfinite(flat)
    finite_values = flat[finite]
    summary: dict[str, Any] = {
        "shape": list(tensor.shape),
        "numel": int(flat.numel()),
        "nan_count": int(torch.isnan(flat).sum().item()),
        "inf_count": int(torch.isinf(flat).sum().item()),
        "finite_count": int(finite.sum().item()),
    }
    if finite_values.numel():
        summary.update(
            {
                "min": float(finite_values.min().item()),
                "max": float(finite_values.max().item()),
                "mean": float(finite_values.mean().item()),
            }
        )
    return summary


def _metadata_to_dict(run_metadata: Any) -> dict[str, Any]:
    if run_metadata is None:
        return {}
    if isinstance(run_metadata, Mapping):
        return dict(run_metadata)
    if OmegaConf is not None and OmegaConf.is_config(run_metadata):
        container = OmegaConf.to_container(run_metadata, resolve=True)
        return dict(container) if isinstance(container, Mapping) else {}
    return {}


def _jsonable(value: Any) -> Any:
    from enactive.core.common.json_utils import to_jsonable

    return to_jsonable(value, finite_floats=True, fallback="str")


__all__ = ["RLAuditLogger", "summarize_tensor"]
