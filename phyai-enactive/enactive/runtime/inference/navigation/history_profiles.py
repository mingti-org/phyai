"""Navigation history-profile configuration."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


_MIXED_MODES = {"weighted_mixed"}


def _midpoint_float(value: Any, default: float) -> float:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (float(value[0]) + float(value[1])) / 2.0
    return float(default)


def _midpoint_int(value: Any, default: int) -> int:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(round((int(value[0]) + int(value[1])) / 2.0))
    return int(default)


def _materialize_choice(choice: dict[str, Any]) -> dict[str, Any]:
    sampling = {
        key: deepcopy(value)
        for key, value in choice.items()
        if key
        not in {
            "weight",
            "k_range",
            "gamma_range",
            "stride_range",
            "recent_m_range",
        }
    }
    mode = str(sampling.get("mode") or "").strip().lower()
    sampling["mode"] = mode
    if mode in {"arc_eqfar", "frame_ebbinghaus"}:
        sampling["k"] = _midpoint_float(choice.get("k_range"), choice.get("k", 3.0))
    if mode == "arc_eqfar":
        sampling["recent_m"] = _midpoint_float(
            choice.get("recent_m_range"), choice.get("recent_m", 3.0)
        )
    if mode == "temporal_decay":
        sampling["gamma"] = _midpoint_float(
            choice.get("gamma_range"), choice.get("gamma", 0.12)
        )
    if mode == "replan_sparse":
        sampling["stride"] = _midpoint_int(
            choice.get("stride_range"), choice.get("stride", 6)
        )
    return sampling


def _profile_entry(
    *,
    sampling: dict[str, Any],
    description: str,
    requires_dense_history: bool = False,
) -> dict[str, Any]:
    return {
        "sampling": deepcopy(sampling),
        "description": str(description),
        "requires_dense_history": bool(requires_dense_history),
    }


def build_history_profile_catalog(base_config: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Build planner-selectable profiles from the checkpoint's trained sampler.

    The Codex planner only chooses profile names. Sampling parameters and frame
    indices stay under local runtime control, so an API response cannot invent
    an unseen history layout.
    """

    base = deepcopy(base_config or {"mode": "frame_ebbinghaus", "k": 3.0})
    base_mode = str(base.get("mode") or "frame_ebbinghaus").strip().lower()
    catalog: dict[str, dict[str, Any]] = {}
    default_name = "checkpoint_mixed" if base_mode in _MIXED_MODES else "checkpoint_default"
    catalog[default_name] = _profile_entry(
        sampling=base,
        description="Use the checkpoint-local training sampler without semantic routing.",
    )

    choices = list(base.get("choices") or []) if base_mode in _MIXED_MODES else [base]
    for raw_choice in choices:
        if not isinstance(raw_choice, dict):
            continue
        sampling = _materialize_choice(raw_choice)
        mode = str(sampling.get("mode") or "").strip().lower()
        if mode == "arc_eqfar" and "route_coverage" not in catalog:
            catalog["route_coverage"] = _profile_entry(
                sampling=sampling,
                description=(
                    "Balance recent visual grounding with broad walked-route coverage; "
                    "the default profile for normal navigation."
                ),
            )
        elif mode == "temporal_decay" and "recent_context" not in catalog:
            catalog["recent_context"] = _profile_entry(
                sampling=sampling,
                description=(
                    "Bias the configured front history toward recent observations for "
                    "local turns, verification, or recovery."
                ),
            )
        elif mode == "replan_sparse" and "sparse_replan" not in catalog:
            catalog["sparse_replan"] = _profile_entry(
                sampling=sampling,
                description=(
                    "Sample a sparse dense-client trajectory; only valid when the client "
                    "provides intermediate history samples."
                ),
                requires_dense_history=True,
            )
        elif mode == "random_global" and "global_recall" not in catalog:
            catalog["global_recall"] = _profile_entry(
                sampling=sampling,
                description="Recall globally distributed frames from the observed episode history.",
            )
        elif mode == "frame_ebbinghaus" and "frame_curve" not in catalog:
            catalog["frame_curve"] = _profile_entry(
                sampling=sampling,
                description="Use the trained frame-index Ebbinghaus history curve.",
            )

    return catalog


def default_history_profile(catalog: dict[str, dict[str, Any]]) -> str:
    for name in (
        "route_coverage",
        "checkpoint_mixed",
        "checkpoint_default",
        "frame_curve",
        "recent_context",
        "global_recall",
    ):
        if name in catalog:
            return name
    if not catalog:
        raise ValueError("history profile catalog is empty")
    return next(iter(catalog))


def resolve_history_profile(
    catalog: dict[str, dict[str, Any]],
    requested: str | None,
    *,
    dense_history: bool,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    fallback = default_history_profile(catalog)
    requested_name = str(requested or "").strip()
    effective = requested_name if requested_name in catalog else fallback
    reason = "selected"
    if requested_name not in catalog:
        reason = "unknown_profile_fallback"
    entry = catalog[effective]
    if bool(entry.get("requires_dense_history")) and not dense_history:
        effective = fallback
        entry = catalog[effective]
        reason = "dense_history_required_fallback"
    return (
        effective,
        deepcopy(entry.get("sampling") or {}),
        {
            "requested_profile": requested_name,
            "effective_profile": effective,
            "reason": reason,
            "dense_history": bool(dense_history),
        },
    )


def history_profiles_for_prompt(catalog: dict[str, dict[str, Any]]) -> dict[str, str]:
    return {
        name: str(entry.get("description") or "")
        for name, entry in catalog.items()
    }
