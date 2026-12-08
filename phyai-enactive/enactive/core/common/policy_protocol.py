"""Lightweight failure and session ACK contracts, including Python 3.9 clients."""

from __future__ import annotations

import errno
import math
import re


def resource_error_kind(error):
    """Classify explicit allocation evidence; an arbitrary process exit is not OOM."""
    seen = set()
    observed = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        observed.add(getattr(error, "error_kind", None))
        message = str(error)
        if isinstance(error, MemoryError) or isinstance(error, OSError) and error.errno == errno.ENOMEM:
            return "cpu_oom"
        # Native subprocesses preserve tracebacks rather than exception objects.
        if re.search(r"\b(?:MemoryError|_ArrayMemoryError)\b|\bstd::bad_alloc\b|Cannot allocate memory|DefaultCPUAllocator.*allocate", message):
            return "cpu_oom"
        if "cuda" in message.lower() and "out of memory" in message.lower():
            observed.add("cuda_oom")
        if re.search(r"terminated_by=SIG[A-Z0-9]+", message):
            observed.add("unknown_termination")
        response = getattr(error, "response", None)
        if response is not None:
            try:
                payload = response.json()
            except (ValueError, TypeError):
                payload = None
            if isinstance(payload, dict):
                observed.add(payload.get("error_kind"))
        error = getattr(error, "__cause__", None) or getattr(error, "__context__", None)
    # A CUDA allocation failure can itself be followed by a host allocation
    # failure during handling. Any host/forced-exit evidence must freeze launches.
    for kind in ("cpu_oom", "unknown_termination", "cuda_oom"):
        if kind in observed:
            return kind
    return "execution_error"


def episode_end_acknowledged(result: object) -> bool:
    """Check whether a policy reply confirms release."""
    return (
        isinstance(result, dict)
        and result.get("ok") is not False
        and result.get("status") != "ignored"
        and (result.get("status") == "success" or result.get("ok") is True)
    )


def validate_episode_end(result, event_id):
    """Require the actual registry ACK, never HTTP success alone."""
    if not episode_end_acknowledged(result) or result.get("event_id") != event_id:
        raise ValueError("policy session release was not acknowledged: %r" % result)
    return result


def navigation_stop_policy(raw: dict) -> tuple[float | None, bool]:
    """Read the native executor's yaw tolerance without selecting a backend."""
    if "motion_yaw_tolerance_deg" not in raw:
        return None, False
    value = raw["motion_yaw_tolerance_deg"]
    if isinstance(value, (bool, str, bytes)) or value is None:
        raise ValueError("motion_yaw_tolerance_deg must be a finite number in (0, 180)")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("motion_yaw_tolerance_deg must be a finite number in (0, 180)") from exc
    if not math.isfinite(numeric) or not 0.0 < numeric < 180.0:
        raise ValueError("motion_yaw_tolerance_deg must be a finite number in (0, 180)")
    return numeric, True
