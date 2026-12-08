# -*- coding: utf-8 -*-
"""Result container returned by dataset builders."""

from __future__ import annotations

import math
from dataclasses import dataclass


StateLayout = tuple[tuple[str, int], ...]


@dataclass
class VLADataBuildResult:
    data_kind: str
    train_dataset: object
    eval_dataset: object | None
    norm_stats: dict | None
    sample_contract: str = "vla"
    collation_contract: str = "single_step"
    train_sampler: object | None = None
    train_batch_sampler: object | None = None
    checkpoint_norm_stats: dict | None = None
    checkpoint_metadata: dict | None = None
    reduce_action_horizon_stats: bool = False
    canonical_history_target_path_length_m: float | None = None
    canonical_sampling_rule: dict | None = None
    navigation_training_tasks: tuple[str, ...] = ()
    navigation_normalization_sources: dict | None = None
    state_layouts: tuple[StateLayout, ...] = ()

    def state_prompt_width(self) -> int | None:
        """Resolve one ordered, unpadded state layout for the understanding stream."""
        if self.data_kind == "vqa":
            return None
        layouts = set(self.state_layouts)
        if not layouts or () in layouts:
            raise ValueError("The trajectory reader must declare its unpadded state layout for state prompts")
        if len(layouts) != 1:
            raise ValueError(f"State prompts require one ordered state layout across trajectory sources: {sorted(layouts)}")
        return sum(width for _, width in layouts.pop())


def physical_state_layout(metadata: dict) -> StateLayout:
    """Read the vector and its order from the physical sample's feature contract."""
    ((key, state),) = metadata["modalities"]["state"].items()
    (width,) = state["shape"]
    if type(width) is not int or width <= 0:
        raise ValueError("Physical state must declare a positive vector width")
    names = state.get("dimension_names")
    if names:
        if len(names) != width:
            raise ValueError("Physical state axis names do not match the state shape")
        return tuple((str(name), 1) for name in names)
    return ((str(state.get("source_key", key)), width),)


def merge_canonical_history_targets(
    results: list[VLADataBuildResult],
) -> float | None:
    """Merge data-builder history contracts that must share one online value."""

    return merge_canonical_history_target_values(
        [result.canonical_history_target_path_length_m for result in results]
    )


def merge_canonical_history_target_values(
    values: list[float | None],
) -> float | None:
    """Merge resolved source values into the policy's single online contract."""

    if not values:
        return None
    target = values[0]
    for other in values[1:]:
        if target is None or other is None:
            matches = target is None and other is None
        else:
            matches = math.isclose(float(target), float(other), rel_tol=0.0, abs_tol=1e-9)
        if not matches:
            raise ValueError(
                "Mixed trajectory builders produced incompatible canonical history "
                f"targets: {target!r} versus {other!r}"
            )
    return target


def merge_canonical_sampling_rules(values: list[dict | None]) -> dict | None:
    if not values:
        return None
    first = values[0]
    if any(value != first for value in values[1:]):
        raise ValueError("Mixed trajectory builders produced incompatible canonical sampling rules")
    return first
