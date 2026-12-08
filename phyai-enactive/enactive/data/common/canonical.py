# -*- coding: utf-8 -*-
"""Canonical-action config desugaring shared by navigation data builders."""

from __future__ import annotations

import math
from enactive.core.common.spatial_sampling import resolve_sampling_rule
from enactive.data.common.result import StateLayout


NAVIGATION_STATE_LAYOUT: StateLayout = (("state.drone", 4),)


def canonical_action_config_from_traj_align(value) -> dict | None:
    """Desugar the single ``traj_align_length_m`` knob into the internal config.

    ``traj_align_length_m`` (top-level default or per-dataset override) replaces
    the old ``enable_canonical_action`` / ``canonical_action`` block. Semantics:

      < 0 (or absent): no trajectory alignment            -> None
      == 0:            align on, target auto-inferred       -> {"enabled": True}
      > 0:             align on, fixed target               -> {"enabled": True,
                                                               "target_path_length_m": v}

    When the result is enabled with no ``target_path_length_m`` (the ``==0`` case)
    the builder resolves the target from per-dataset horizon path length
    (``_resolve_map_canonical_action_config`` / ``_resolve_enactive_canonical_action_config``).
    """
    if value is None:
        return None
    v = float(value)
    if v < 0:
        return None
    if v == 0:
        return {"enabled": True}
    return {"enabled": True, "target_path_length_m": v}


def _canonical_action_config_from_dataset_cfg(dataset_cfg: dict) -> dict | None:
    cfg = canonical_action_config_from_traj_align(dataset_cfg.get("traj_align_length_m"))
    # decel_zone_m rides alongside the canonical config: within this distance (m)
    # to the goal the forward step decelerates toward ~0; 0 = uniform
    # (original behaviour). Default 1.5m ON when canonical alignment is enabled
    # (== one canonical window: cruise until the goal is within one predicted
    # window, then decelerate for the final approach).
    if cfg is not None:
        zone = dataset_cfg.get("decel_zone_m")
        cfg["decel_zone_m"] = float(zone) if zone is not None else 1.5
        cfg["sampling_rule"] = resolve_sampling_rule(dataset_cfg.get("canonical_sampling_rule", "arc_length_v1"))
    return cfg


def resolved_canonical_history_target_path_length_m(
    canonical_action: dict | None,
) -> float | None:
    """Return the resolved online history distance for a canonical action contract."""

    if not isinstance(canonical_action, dict) or not bool(
        canonical_action.get("enabled", False)
    ):
        return None
    value = canonical_action.get("target_path_length_m")
    if value is None:
        raise ValueError(
            "Enabled canonical action must resolve target_path_length_m before "
            "checkpoint metadata is built"
        )
    if isinstance(value, bool):
        raise ValueError("canonical target_path_length_m must be a positive finite number")
    try:
        target = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "canonical target_path_length_m must be a positive finite number"
        ) from exc
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError(
            "canonical target_path_length_m must be a positive finite number, "
            f"got {value!r}"
        )
    return target


def resolved_canonical_sampling_rule(canonical_action: dict | None) -> dict | None:
    if not canonical_action or not canonical_action.get("enabled", False):
        return None
    return resolve_sampling_rule(canonical_action.get("sampling_rule", "arc_length_v1"))
