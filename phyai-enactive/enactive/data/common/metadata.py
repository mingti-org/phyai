# -*- coding: utf-8 -*-
"""Shared transform metadata, modality/statistics payloads and option coercion."""

from __future__ import annotations

from typing import Any

from torch.utils.data import Subset

from enactive.core.common.understander_image_resolution import understander_image_metadata
from enactive.data.common.understander_multiview import (
    understander_multiview_metadata,
)


def _install_understander_image_metadata(metadata: dict[str, Any], value: Any = None) -> None:
    resolved = understander_image_metadata(value)
    if value is None:
        for key, item in resolved.items():
            metadata.setdefault(key, item)
    else:
        metadata.update(resolved)


def _install_understander_multiview_metadata(metadata: dict[str, Any], value: Any = None) -> None:
    if value is None:
        return
    metadata.update(understander_multiview_metadata(value))


def _positive_int_or_none(value) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _unwrap_dataset(dataset):
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset


def _dataset_metadata_to_json(dataset) -> dict[str, Any] | None:
    dataset = _unwrap_dataset(dataset)
    merged = getattr(dataset, "merged_metadata", None)
    if isinstance(merged, dict) and merged:
        result = {}
        for tag, metadata in merged.items():
            key = getattr(tag, "value", str(tag)).lower()
            result[key] = metadata.model_dump(mode="json") if hasattr(metadata, "model_dump") else metadata
        return result

    metadata = getattr(dataset, "metadata", None)
    if metadata is not None:
        tag = getattr(getattr(dataset, "tag", None), "value", None) or getattr(metadata, "embodiment_tag", "drone")
        key = getattr(tag, "value", str(tag)).lower()
        payload = metadata.model_dump(mode="json") if hasattr(metadata, "model_dump") else metadata
        return {key: payload}

    return None


def _nested_pair_map(left: Any, right: Any, fn) -> Any:
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return [_nested_pair_map(a, b, fn) for a, b in zip(left, right)]
    return fn(float(left), float(right))


def _stats_with_required_fields(stats: dict[str, Any]) -> dict[str, Any]:
    payload = dict(stats or {})
    if "min" not in payload and "q01" in payload:
        payload["min"] = payload["q01"]
    if "max" not in payload and "q99" in payload:
        payload["max"] = payload["q99"]
    if "q01" not in payload and "min" in payload:
        payload["q01"] = payload["min"]
    if "q99" not in payload and "max" in payload:
        payload["q99"] = payload["max"]
    if "mean" not in payload and "min" in payload and "max" in payload:
        payload["mean"] = _nested_pair_map(payload["min"], payload["max"], lambda a, b: (a + b) / 2.0)
    if "std" not in payload and "min" in payload and "max" in payload:
        payload["std"] = _nested_pair_map(payload["min"], payload["max"], lambda a, b: max((b - a) / 2.0, 0.0))
    return payload


def _default_modalities() -> dict[str, Any]:
    return {
        "video": {"ego_view": {"resolution": [640, 480], "channels": 3, "fps": 10.0}},
        "state": {
            "drone": {"absolute": True, "rotation_type": None, "shape": [4], "continuous": True},
            "drone_relative_pose_understander_to_generator": {
                "absolute": False,
                "rotation_type": None,
                "shape": [4],
                "continuous": True,
            },
        },
        "action": {
            "delta_pose": {"absolute": False, "rotation_type": None, "shape": [4], "continuous": True},
            "farthest_point": {"absolute": False, "rotation_type": None, "shape": [4], "continuous": True},
            "abs_pose": {"absolute": True, "rotation_type": None, "shape": [4], "continuous": True},
        },
    }


def _ensure_metadata_from_norm_stats(norm_stats: dict[str, Any] | None, trajectory_representation: str) -> dict[str, Any]:
    norm_stats = dict(norm_stats or {})
    action_stats = _stats_with_required_fields(norm_stats.get("action") or {})
    state_stats = _stats_with_required_fields(
        norm_stats.get("state")
        or {
            "min": [-1.0, -1.0, -1.0, -180.0],
            "max": [1.0, 1.0, 1.0, 180.0],
        }
    )
    trajectory_representation = str(trajectory_representation).lower()
    abs_pose_stats = (
        _stats_with_required_fields(norm_stats.get("traj") or action_stats)
        if trajectory_representation == "chunk_anchor"
        else action_stats
    )

    action_payload = {
        "delta_pose": action_stats,
        "farthest_point": action_stats,
        "abs_pose": abs_pose_stats,
    }
    return {
        "drone": {
            "statistics": {
                "state": {
                    "drone": state_stats,
                    "drone_relative_pose_understander_to_generator": state_stats,
                },
                "action": action_payload,
            },
            "modalities": _default_modalities(),
            "embodiment_tag": "drone",
        }
    }


def _apply_norm_stats_to_metadata(metadata: dict[str, Any], norm_stats: dict[str, Any] | None, trajectory_representation: str) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        metadata = {}
    if "drone" not in metadata:
        return _ensure_metadata_from_norm_stats(norm_stats, trajectory_representation)

    norm_stats = dict(norm_stats or {})
    drone = metadata.setdefault("drone", {})
    stats = drone.setdefault("statistics", {})
    state_stats = stats.setdefault("state", {})
    action_stats = stats.setdefault("action", {})
    drone.setdefault("modalities", _default_modalities())
    drone.setdefault("embodiment_tag", "drone")

    if norm_stats.get("state"):
        state_payload = _stats_with_required_fields(norm_stats["state"])
        state_stats["drone"] = state_payload
        state_stats.setdefault("drone_relative_pose_understander_to_generator", state_payload)

    if norm_stats.get("action"):
        action_payload = _stats_with_required_fields(norm_stats["action"])
        action_key = "abs_pose" if str(trajectory_representation).lower() == "chunk_anchor" else "delta_pose"
        action_stats[action_key] = action_payload
        if action_key == "delta_pose":
            action_stats.setdefault("farthest_point", action_payload)

    if (
        str(trajectory_representation).lower() == "chunk_anchor"
        and norm_stats.get("traj")
    ):
        action_stats["abs_pose"] = _stats_with_required_fields(norm_stats["traj"])

    return metadata


def build_vla_metadata(*, vla_build, trajectory_representation: str = "step_delta") -> dict[str, Any]:
    """Return data-owned modality/statistics payload without a checkpoint ABI."""

    if (vla_build.norm_stats or {}).get("schema") == "navigation_normalization_v1":
        return {"navigation_normalization_sources": vla_build.navigation_normalization_sources or {}}
    checkpoint_metadata = getattr(vla_build, "checkpoint_metadata", None)
    if checkpoint_metadata is not None:
        metadata = dict(checkpoint_metadata)
    else:
        metadata = _dataset_metadata_to_json(vla_build.train_dataset)
        metadata = _apply_norm_stats_to_metadata(
            metadata or {},
            vla_build.norm_stats,
            trajectory_representation,
        )

    return metadata
