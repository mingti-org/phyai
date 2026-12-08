"""Registry mapping online simulator backend names to evaluation result finalizers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any


def resolve_online_result_finalizer(backend_name: str) -> Callable[[Path, dict[str, Any]], int] | None:
    """Return the evaluation-owned result finalizer for *backend_name*, if any."""
    normalized = str(backend_name or "").strip().lower()
    if normalized == "hm3d":
        from enactive.evaluation.online.hm3d_results import finalize_results

        return finalize_results
    if normalized == "ovon":
        from enactive.evaluation.online.ovon_results import finalize_results

        return finalize_results
    return None
