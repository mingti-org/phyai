from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class VisualDiverseEntry:
    frame_index: int
    feature: np.ndarray
    replaced_count: int = 0
    last_similarity: float | None = None


class VisualDiverseHistoryPool:
    """Online visual keyframe pool for simulator inference.

    Consecutive visually similar frames collapse into one pool entry, with the
    newest frame replacing the previous representative. Frame selection then
    samples uniformly over those visual runs so the fixed VLM history is broad
    and less repetitive.
    """

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.94,
        feature_size: int = 32,
        max_entries: int = 512,
    ) -> None:
        self.similarity_threshold = float(similarity_threshold)
        self.feature_size = max(4, int(feature_size))
        self.max_entries = max(0, int(max_entries))
        self.entries: list[VisualDiverseEntry] = []
        self.all_entries: list[VisualDiverseEntry] = []
        self.total_frames = 0
        self.total_replacements = 0
        self.last_similarity: float | None = None
        self.last_action = "empty"

    def reset(self) -> None:
        self.entries = []
        self.all_entries = []
        self.total_frames = 0
        self.total_replacements = 0
        self.last_similarity = None
        self.last_action = "reset"

    def configure(
        self,
        *,
        similarity_threshold: float | None = None,
        feature_size: int | None = None,
        max_entries: int | None = None,
    ) -> None:
        if similarity_threshold is not None:
            self.similarity_threshold = float(similarity_threshold)
        if feature_size is not None:
            self.feature_size = max(4, int(feature_size))
        if max_entries is not None:
            self.max_entries = max(0, int(max_entries))

    def update(self, frame: np.ndarray, *, frame_index: int) -> None:
        feature = self._feature(frame)
        self.all_entries.append(VisualDiverseEntry(frame_index=int(frame_index), feature=feature))
        self.total_frames += 1
        if not self.entries:
            self.entries.append(VisualDiverseEntry(frame_index=int(frame_index), feature=feature))
            self.last_similarity = None
            self.last_action = "add_first"
            return

        similarity = image_feature_similarity(self.entries[-1].feature, feature)
        self.last_similarity = similarity
        if similarity >= self.similarity_threshold:
            prev = self.entries[-1]
            self.entries[-1] = VisualDiverseEntry(
                frame_index=int(frame_index),
                feature=feature,
                replaced_count=int(prev.replaced_count) + 1,
                last_similarity=float(similarity),
            )
            self.total_replacements += 1
            self.last_action = "replace_latest"
        else:
            self.entries.append(
                VisualDiverseEntry(
                    frame_index=int(frame_index),
                    feature=feature,
                    last_similarity=float(similarity),
                )
            )
            self.last_action = "add_distinct"
            self._prune_if_needed()

    def select_indices(
        self,
        *,
        num_frames: int,
        current_index: int,
        include_current: bool = True,
        include_start: bool = False,
    ) -> np.ndarray:
        count = max(1, int(num_frames))
        current = max(0, int(current_index))
        if not self.entries:
            return np.full((count,), current, dtype=np.int64)

        indices = [int(entry.frame_index) for entry in self.entries]
        if include_start and (not indices or indices[0] != 0):
            indices.insert(0, 0)
        if include_current and (not indices or indices[-1] != current):
            indices.append(current)
        indices = sorted(set(max(0, min(current, int(idx))) for idx in indices))
        # Always fill the fixed VLM history budget (top up from the full cached
        # pool by visual distance, then pad by repeating the earliest frame) so
        # the model always receives ``count`` frames -- its ~10-frame contract.
        if len(indices) < count:
            indices = self._fill_by_visual_distance(
                selected_indices=indices,
                count=count,
                current_index=current,
            )

        if len(indices) >= count:
            positions = np.linspace(0, len(indices) - 1, count)
            selected = [indices[int(round(pos))] for pos in positions]
        else:
            selected = list(indices)
            while len(selected) < count:
                selected.insert(0, selected[0])

        return np.asarray(selected[-count:], dtype=np.int64)

    def debug(self, *, selected_indices: np.ndarray | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "pool_entries": len(self.entries),
            "total_frames": int(self.total_frames),
            "total_replacements": int(self.total_replacements),
            "all_cached_frames": len(self.all_entries),
            "similarity_threshold": float(self.similarity_threshold),
            "feature_size": int(self.feature_size),
            "max_entries": int(self.max_entries),
            "last_similarity": self.last_similarity,
            "last_action": self.last_action,
            "pool_frame_indices": [int(entry.frame_index) for entry in self.entries],
        }
        if selected_indices is not None:
            arr = np.asarray(selected_indices, dtype=np.int64)
            payload["selected_indices"] = arr.tolist()
            payload["selected_frame_count"] = int(arr.size)
            payload["selected_unique_count"] = int(np.unique(arr).size)
            payload["selected_max_similarity"] = self.selected_max_similarity(arr)
        return payload

    def _feature(self, frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(frame)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"Expected HxWx3 image for visual-diverse history, got {arr.shape}")
        rgb = arr[..., :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        return cv2.resize(
            rgb,
            (self.feature_size, self.feature_size),
            interpolation=cv2.INTER_AREA,
        )

    def _prune_if_needed(self) -> None:
        if self.max_entries <= 0 or len(self.entries) <= self.max_entries:
            return
        positions = np.linspace(0, len(self.entries) - 1, self.max_entries)
        keep = sorted(set(int(round(pos)) for pos in positions))
        if keep[-1] != len(self.entries) - 1:
            keep[-1] = len(self.entries) - 1
        self.entries = [self.entries[idx] for idx in keep]

    def _fill_by_visual_distance(
        self,
        *,
        selected_indices: list[int],
        count: int,
        current_index: int,
    ) -> list[int]:
        selected = sorted(set(int(idx) for idx in selected_indices))
        selected_set = set(selected)
        feature_by_index = {int(entry.frame_index): entry.feature for entry in self.all_entries}
        candidates = [
            entry
            for entry in self.all_entries
            if 0 <= int(entry.frame_index) <= int(current_index) and int(entry.frame_index) not in selected_set
        ]
        while len(selected) < int(count) and candidates:
            best_pos = 0
            best_score = -1.0
            if selected:
                selected_features = [feature_by_index[idx] for idx in selected if idx in feature_by_index]
            else:
                selected_features = []
            for pos, candidate in enumerate(candidates):
                if selected_features:
                    score = min(
                        1.0 - image_feature_similarity(candidate.feature, feature)
                        for feature in selected_features
                    )
                else:
                    score = float(candidate.frame_index)
                if score > best_score or (
                    abs(score - best_score) <= 1e-8
                    and int(candidate.frame_index) > int(candidates[best_pos].frame_index)
                ):
                    best_pos = pos
                    best_score = float(score)
            chosen = candidates.pop(best_pos)
            selected.append(int(chosen.frame_index))
            selected_set.add(int(chosen.frame_index))
            candidates = [entry for entry in candidates if int(entry.frame_index) not in selected_set]
        return sorted(selected)

    def selected_max_similarity(self, selected_indices: np.ndarray) -> float | None:
        indices = [int(idx) for idx in np.asarray(selected_indices, dtype=np.int64).tolist()]
        if len(set(indices)) < 2:
            return None
        feature_by_index = {int(entry.frame_index): entry.feature for entry in self.all_entries}
        features = [feature_by_index[idx] for idx in indices if idx in feature_by_index]
        if len(features) < 2:
            return None
        max_similarity = 0.0
        for i, feature_a in enumerate(features):
            for feature_b in features[i + 1 :]:
                max_similarity = max(max_similarity, image_feature_similarity(feature_a, feature_b))
        return float(max_similarity)


def image_feature_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return a bounded 0..1 similarity from low-resolution RGB features."""
    fa = np.asarray(a, dtype=np.float32)
    fb = np.asarray(b, dtype=np.float32)
    if fa.shape != fb.shape:
        raise ValueError(f"Feature shapes must match, got {fa.shape} and {fb.shape}")
    distance = float(np.mean(np.abs(fa - fb)) / 255.0)
    return float(np.clip(1.0 - distance, 0.0, 1.0))
