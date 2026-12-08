"""Public session-snapshot checkpoint save/restore with uniform nanosecond clock shift (L5)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from .session import SpaceSimSessionCore

SCHEMA_VERSION = "spacemind_checkpoint_v2"


@dataclass(frozen=True)
class CheckpointBundle:
    """Self-contained checkpoint referencing a server-side SpaceSim checkpoint ID and public metadata."""

    schema: str
    checkpoint_id: str
    sim_time_ns: int
    driven_steps: int
    frame_name: str
    frame_epoch: int
    active_arm: str
    extra: Dict[str, Any] = field(default_factory=dict)


def _shift_timestamps(obj: Any, delta_ns: int) -> Any:
    if delta_ns == 0:
        return obj
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if (
                k.endswith("_ns")
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
            ):
                out[k] = int(v) + int(delta_ns)
            else:
                out[k] = _shift_timestamps(v, delta_ns)
        return out
    if isinstance(obj, list):
        return [_shift_timestamps(item, delta_ns) for item in obj]
    return obj


def save_session_checkpoint(
    session: SpaceSimSessionCore,
    path: Path,
    *,
    frame_name: str,
    frame_epoch: int,
    active_arm: str,
    extra: Optional[Dict[str, Any]] = None,
) -> CheckpointBundle:
    """Save a server-side physics checkpoint and write clean public JSON metadata (zero private reflection)."""
    resp = session.save_checkpoint()
    ckpt_id = str(resp.get("checkpoint_id") or "")
    if not ckpt_id:
        raise ValueError(
            f"SpaceSim save_checkpoint response missing checkpoint_id: {resp}"
        )
    sim_ns = int(session.raw_obs.get("sim_time_ns") or 0)
    bundle = CheckpointBundle(
        schema=SCHEMA_VERSION,
        checkpoint_id=ckpt_id,
        sim_time_ns=sim_ns,
        driven_steps=int(session.state.driven_steps),
        frame_name=str(frame_name),
        frame_epoch=int(frame_epoch),
        active_arm=str(active_arm),
        extra=dict(extra or {}),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema": bundle.schema,
                "checkpoint_id": bundle.checkpoint_id,
                "sim_time_ns": bundle.sim_time_ns,
                "driven_steps": bundle.driven_steps,
                "frame_name": bundle.frame_name,
                "frame_epoch": bundle.frame_epoch,
                "active_arm": bundle.active_arm,
                "extra": bundle.extra,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return bundle


def restore_session_checkpoint(
    session: SpaceSimSessionCore, path: Path
) -> CheckpointBundle:
    """Restore server-side checkpoint and shift all ``*_ns`` metadata timestamps uniformly (fixes P1-4)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema: {raw.get('schema')!r}")
    ckpt_id = str(raw["checkpoint_id"])
    session.restore_checkpoint(ckpt_id)
    now_ns = int(session.raw_obs.get("sim_time_ns") or 0)
    saved_ns = int(raw.get("sim_time_ns") or 0)
    clock_shift_ns = now_ns - saved_ns
    shifted_extra = _shift_timestamps(dict(raw.get("extra") or {}), clock_shift_ns)
    return CheckpointBundle(
        schema=SCHEMA_VERSION,
        checkpoint_id=ckpt_id,
        sim_time_ns=now_ns,
        driven_steps=int(session.state.driven_steps),
        frame_name=str(raw.get("frame_name") or "cubesat_bus"),
        frame_epoch=int(raw.get("frame_epoch") or 0),
        active_arm=str(raw.get("active_arm") or "main"),
        extra=shifted_extra,
    )
