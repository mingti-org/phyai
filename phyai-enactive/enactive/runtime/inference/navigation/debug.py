"""Navigation policy request recording and debug-path helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from enactive.runtime.protocol import SimulatorActionPlan


def _jsonable(value: Any) -> Any:
    from enactive.core.common.json_utils import to_jsonable

    return to_jsonable(value, fallback="repr")


def resolve_debug_dir(req_data: dict | None, *, default_debug_dir: Path) -> Path:
    if isinstance(req_data, dict):
        debug_path = str(req_data.get("debug_output_path", "")).strip()
        if debug_path:
            return Path(debug_path)
    return default_debug_dir


class ActRequestRecorder:
    """Optional /act request recorder for offline parity replay."""

    def __init__(self, record_dir: str | Path | None, *, logger) -> None:
        self.record_dir = Path(record_dir) if record_dir else None
        self.logger = logger
        self.seq = 0

    @property
    def enabled(self) -> bool:
        return self.record_dir is not None

    def record(
        self,
        req_data: dict[str, Any],
        actions_list,
        raw_text: str,
        *,
        action_plan: "SimulatorActionPlan | None" = None,
        response: dict[str, Any] | None = None,
    ) -> None:
        if self.record_dir is None:
            return
        try:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            seq = self.seq
            self.seq += 1
            payload = {
                "seq": seq,
                "request": req_data,
                "actions": [int(a) for a in actions_list],
                "raw_text": raw_text,
            }
            if action_plan is not None:
                payload["action_plan"] = {
                    "wants_stop": bool(action_plan.wants_stop),
                    "discrete_actions": [int(a) for a in action_plan.discrete_actions],
                    "action_chunk": _jsonable(action_plan.action_chunk),
                    "trajectory_representation": str(action_plan.trajectory_representation),
                    "execute_horizon": action_plan.execute_horizon,
                    "extra": _jsonable(action_plan.extra),
                }
            if response is not None:
                payload["response"] = _jsonable(response)
            with open(self.record_dir / f"step_{seq:05d}.json", "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
        except Exception as exc:
            self.logger.warning("Request recording failed (seq=%s): %s", self.seq, exc)
