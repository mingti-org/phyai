# -*- coding: utf-8 -*-
"""Action normalization using statistics of the final transformed targets."""
from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field, PrivateAttr

from enactive.data.trajectory.map.schema import DatasetStatisticalValues
from enactive.data.trajectory.map.transform.state_action import StateActionTransform


class PostTransformActionNormalizer(StateActionTransform):
    """Install post-transform action statistics and apply the configured normalization."""
    action_horizon: int = Field(32, description="Target action horizon.")
    key_action_horizon: int = Field(8, description="Key/hist action horizon.")
    canonical_sampling_rule: dict | str = "arc_length_v1"
    canonical_decel_zone_m: float = 0.0
    canonical_action_enabled: bool = Field(False, description="Use canonical-spatial post-transform stats.")
    canonical_target_path_length_m: float | None = Field(
        None,
        description="Resolved canonical future path length in meters.",
    )
    stats_max_samples: int = Field(50000, description="Max samples for post-transform stats.")
    stats_seed: int = Field(42, description="Random seed for stats sampling.")
    stats_num_workers: int = Field(0, description="Thread count for stats recomputation.")
    _post_transform_stats_ready: bool = PrivateAttr(default=False)

    def _maybe_install_post_transform_stats(self, dataset):
        if self._post_transform_stats_ready or dataset is None:
            return

        # Eval 模式不需要安装 post-transform stats；eval 的 normalize/denormalize
        # 由 MetadataNormalizer（metadata json / checkpoint config）统一处理。
        if not self.training:
            return

        dataset_path = getattr(dataset, "dataset_path", None)
        metadata = getattr(dataset, "metadata", None)
        if dataset_path is None or metadata is None:
            return

        action_keys = []
        for full_key in list(self.apply_to) + list(self.normalization_modes):
            if isinstance(full_key, str) and full_key.startswith("action."):
                action_key = full_key.split(".", 1)[1]
                if action_key not in action_keys:
                    action_keys.append(action_key)
        if not action_keys:
            return

        if self.canonical_action_enabled:
            if self.canonical_target_path_length_m is None:
                raise ValueError(
                    "canonical action stats require an explicitly resolved "
                    "canonical_target_path_length_m"
                )
            from enactive.data.trajectory.map.post_transform_action_stats import (
                get_or_compute_canonical_post_transform_action_stats,
            )

            payload = get_or_compute_canonical_post_transform_action_stats(
                dataset_path=dataset_path,
                action_horizon=self.action_horizon,
                target_path_length_m=self.canonical_target_path_length_m,
                sampling_rule=self.canonical_sampling_rule, decel_zone_m=self.canonical_decel_zone_m,
                max_samples=self.stats_max_samples,
                seed=self.stats_seed,
            )
        else:
            from enactive.data.trajectory.map.transform.post_transform_stats import (
                get_or_compute_post_transform_action_stats_for_ce,
            )

            payload = get_or_compute_post_transform_action_stats_for_ce(
                dataset_path=dataset_path,
                action_horizon=self.action_horizon,
                key_action_horizon=self.key_action_horizon,
                max_samples=self.stats_max_samples,
                seed=self.stats_seed,
                num_workers=self.stats_num_workers,
            )
        action_stats = payload.get("action", {}) if isinstance(payload, dict) else {}

        installed = False
        missing = []
        for action_key in action_keys:
            stats = action_stats.get(action_key)
            if not isinstance(stats, dict):
                missing.append(action_key)
                continue

            metadata.statistics.action[action_key] = DatasetStatisticalValues.model_validate(stats)
            if action_key in metadata.modalities.action:
                shape = tuple(np.asarray(stats["q99"]).shape)
                metadata.modalities.action[action_key] = metadata.modalities.action[
                    action_key
                ].model_copy(update={"shape": shape})
            installed = True

        if missing:
            raise KeyError(
                "post_transform_action_stats.json is missing stats for action key(s): "
                + ", ".join(missing)
            )

        if installed:
            self._post_transform_stats_ready = True
            if self._dataset_metadata is not None:
                super().set_metadata(metadata)

    def prepare_dataset(self, dataset):
        self._maybe_install_post_transform_stats(dataset)

    def apply(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        self._maybe_install_post_transform_stats(kwargs.get("dataset"))
        return super().apply(data, **kwargs)
