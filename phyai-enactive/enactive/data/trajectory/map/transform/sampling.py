# -*- coding: utf-8 -*-
"""Delta index sampling strategies for VLN-CE data configs."""
from __future__ import annotations

import numpy as np
from enactive.data.trajectory.map.dataset import Delta
from enactive.core.common.understander_sampling import (
    normalize_understander_sampling_config,
    sample_understander_indices,
)


def understander_vision_end_offset(memory_size: int) -> int:
    """Return the fixed endpoint offset within the understander memory window."""
    return max(0, int(memory_size) - 1)


def compute_understander_indices(
    base_index: int,
    memory_size: int,
    understander_memory_size: int,
    *,
    states: np.ndarray | None = None,
    understander_sampling: dict | str | None = None,
) -> np.ndarray:
    """Shared Ebbinghaus understander sampler used by both image and state extractors.

    Returns absolute frame indices (NOT yet clipped to [0, max_length-1]).
    The caller is responsible for clipping. Image and state extractors must
    call this with the same base_index/memory_size/understander_memory_size to produce
    identical understander frame selections so per-frame pose deltas can be computed
    against the same frames the ViT actually sees.
    """
    understander_vision_end_idx = understander_vision_end_offset(memory_size)
    understander_vision_end = understander_vision_end_idx - memory_size + 1
    current_index = int(understander_vision_end + base_index)
    cfg = normalize_understander_sampling_config(understander_sampling, num_frames=understander_memory_size)
    max_length = int(states.shape[0]) if states is not None else max(1, current_index + 1)
    return sample_understander_indices(
        current_index=current_index,
        max_length=max_length,
        states=states,
        config=cfg,
    )


def _state_trajectory_from_delta(delta: Delta) -> np.ndarray | None:
    dataset = getattr(delta, "dataset", None)
    traj_df = getattr(dataset, "curr_traj_data", None)
    if dataset is None or traj_df is None:
        return None
    for state_col_name in ("observation.state", "state.drone"):
        if state_col_name not in traj_df.columns:
            continue
        try:
            arr = np.stack([np.asarray(x, dtype=np.float32)[:4] for x in traj_df[state_col_name]])
            return arr.astype(np.float32)
        except Exception:
            return None
    return None


class EnactiveSelectImages(Delta):
    def __init__(
        self,
        generator_vision_end_idx: int,
        memory_size: int = 14,
        understander_memory_size: int = 2,
        generator_memory_size: int = 8,
        understander_sampling: dict | str | None = None,
        *,
        memory_step: int = 1,
    ):
        self.generator_vision_end_idx = generator_vision_end_idx
        self.memory_size = memory_size
        self.understander_memory_size = understander_memory_size
        self.generator_memory_size = generator_memory_size
        self.memory_step = memory_step
        self.understander_sampling = understander_sampling

    def get_indices(self, modality: str, key: str, base_index: int, max_length: int) -> np.ndarray:
        understander_indices = compute_understander_indices(
            base_index,
            self.memory_size,
            self.understander_memory_size,
            states=_state_trajectory_from_delta(self),
            understander_sampling=self.understander_sampling,
        )

        generator_vision_end = self.generator_vision_end_idx - self.memory_size + 1
        generator_vision_start = generator_vision_end - self.generator_memory_size
        generator_video_idx_list = range(
            generator_vision_start * self.memory_step,
            generator_vision_end * self.memory_step,
            self.memory_step,
        )
        generator_indices = np.array([idx + base_index for idx in generator_video_idx_list])
        indices = np.concatenate([understander_indices, generator_indices])
        indices = np.clip(indices, 0, max_length - 1)
        return indices

    def get_max_delta(self) -> int:
        return 1


class EnactiveUnderstanderStatesDelta(Delta):
    """Extract state at the same Ebbinghaus indices used by ``EnactiveSelectImages``.

    Output shape: ``[understander_memory_size, state_dim]``. The last row corresponds
    to the *current* understander frame (closest to base_index); earlier rows are
    older frames, sorted ascending by absolute frame index. ``base_index`` is
    aligned with ``EnactiveSelectImages`` via the shared
    :func:`understander_vision_end_offset` -> :func:`compute_understander_indices` path.
    """

    def __init__(self, memory_size: int, understander_memory_size: int, understander_sampling: dict | str | None = None):
        self.memory_size = memory_size
        self.understander_memory_size = understander_memory_size
        self.understander_sampling = understander_sampling

    def get_indices(self, modality: str, key: str, base_index: int, max_length: int) -> np.ndarray:
        understander_indices = compute_understander_indices(
            base_index,
            self.memory_size,
            self.understander_memory_size,
            states=_state_trajectory_from_delta(self),
            understander_sampling=self.understander_sampling,
        )
        understander_indices = np.clip(understander_indices, 0, max_length - 1)
        return understander_indices

    def get_max_delta(self) -> int:
        return 1


class PointGoalIndices(Delta):
    """Select state, current-view, and fixed-horizon point-goal indices."""

    def __init__(self, state_indices: list[int], memory_size: int, understander_goal_step: int) -> None:
        self.state_indices = state_indices
        self.memory_size = memory_size
        self.understander_goal_step = understander_goal_step

    def get_indices(self, modality: str, key: str, base_index: int, max_length: int) -> np.ndarray:
        understander_vision_end_idx = understander_vision_end_offset(self.memory_size)
        understander_vision_end = understander_vision_end_idx - self.memory_size + 1
        understander_goal_index = base_index + understander_vision_end + self.understander_goal_step
        state_indices = [idx + base_index for idx in self.state_indices]
        indices = np.array(state_indices + [understander_vision_end + base_index] + [understander_goal_index])
        indices = np.clip(indices, 0, max_length - 1)
        return indices

    def get_max_delta(self) -> int:
        return 1


class SelectActions(Delta):
    def __init__(self, key_action_horizon: int, memory_size: int, hist_action_horizon: int = 0):
        self.key_action_horizon = key_action_horizon
        self.memory_size = memory_size
        self.hist_action_horizon = hist_action_horizon

    def get_indices(self, modality: str, key: str, base_index: int, max_length: int) -> np.ndarray:
        understander_vision_end_idx = understander_vision_end_offset(self.memory_size)
        understander_vision_end = understander_vision_end_idx - self.memory_size + 1
        understander_state_index = base_index + understander_vision_end

        hist_list = []
        if self.hist_action_horizon > 0:
            hist_list = [base_index - self.hist_action_horizon + i
                         for i in range(self.hist_action_horizon)]

        key_list = [base_index + i for i in range(self.key_action_horizon)]

        indices = np.array(hist_list + key_list + [understander_state_index])
        indices = np.clip(indices, 0, max_length - 1)
        return indices

    def get_max_delta(self) -> int:
        return self.key_action_horizon
