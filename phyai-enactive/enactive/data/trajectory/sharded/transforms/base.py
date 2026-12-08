"""Transform base class + NormalizeTransform."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from enactive.core.common.navigation_normalization import normalize_state, normalize_action, denormalize_action


# ---------------------------------------------------------------------------
# Transform 基类
# ---------------------------------------------------------------------------


class Transform(ABC):
    """Transform 基类。支持通过 set_metadata 注入运行时信息。"""

    def __init__(self):
        self._metadata: dict[str, Any] = {}
        self.training = True

    def set_metadata(self, metadata: dict[str, Any]) -> None:
        self._metadata.update(metadata)

    @abstractmethod
    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# NormalizeTransform
# ---------------------------------------------------------------------------

_SUPPORTED_MODES = {"q99", "mean_std", "min_max"}


class NormalizeTransform(Transform):
    """对指定 key 做归一化。

    Args:
        keys: 要归一化的字段名列表。
        mode: ``"q99"`` | ``"mean_std"`` | ``"min_max"``，或 per-key dict。
        eps: 防除零。
    """

    def __init__(
        self,
        keys: list[str],
        mode: str | dict[str, str] = "q99",
        eps: float = 1e-6,
        reduce_horizon_stats: bool | dict[str, bool] = False,
    ):
        super().__init__()
        self.keys = keys
        self.eps = eps
        if isinstance(reduce_horizon_stats, bool):
            self._reduce_horizon_stats = {k: reduce_horizon_stats for k in keys}
        else:
            self._reduce_horizon_stats = {
                k: bool(reduce_horizon_stats.get(k, False)) for k in keys
            }

        if isinstance(mode, str):
            assert mode in _SUPPORTED_MODES, f"Unknown mode {mode!r}"
            self._modes = {k: mode for k in keys}
        else:
            missing = set(keys) - set(mode.keys())
            if missing:
                raise ValueError(f"mode dict missing keys: {missing}")
            for m in mode.values():
                assert m in _SUPPORTED_MODES, f"Unknown mode {m!r}"
            self._modes = mode

        self._stats: dict[str, dict[str, np.ndarray]] | None = None

    def set_metadata(self, metadata: dict[str, Any]) -> None:
        super().set_metadata(metadata)
        if "norm_stats" in metadata:
            self._stats = metadata["norm_stats"]

    @property
    def has_stats(self) -> bool:
        return self._stats is not None

    def reduces_horizon_stats(self, key: str) -> bool:
        """Return the configured horizon-reduction contract for one field."""

        return key in self.keys and bool(self._reduce_horizon_stats.get(key, False))

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if self._stats is None:
            return sample
        for key in self.keys:
            if key in sample and key in self._stats:
                if self._metadata.get("navigation_normalization") is not None:
                    stats = self._stats[key]
                    if key == "state":
                        sample[key] = normalize_state(np.asarray(sample[key], dtype=np.float32), stats["min"], stats["max"])
                        continue
                    if key == "action":
                        sample[key] = normalize_action(np.asarray(sample[key], dtype=np.float32), stats["q01"], stats["q99"], eps=self.eps)
                        continue
                sample[key] = self._normalize(
                    sample[key],
                    self._stats[key],
                    self._modes[key],
                    reduce_horizon_stats=self._reduce_horizon_stats.get(key, False),
                )
        return sample

    def denormalize(self, key: str, value: np.ndarray) -> np.ndarray:
        if self._stats is None or key not in self._stats:
            return value
        if self._metadata.get("navigation_normalization") is not None and key in ("state", "action"):
            stats = self._stats[key]
            if key == "state":
                return denormalize_action(np.clip(value, -1, 1), stats["min"], stats["max"])
            return denormalize_action(value, stats["q01"], stats["q99"])
        return self._denormalize(value, self._stats[key], self._modes[key])

    def _normalize(
        self,
        x: np.ndarray,
        stats: dict,
        mode: str,
        *,
        reduce_horizon_stats: bool = False,
    ) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if mode == "q99":
            q01, q99 = self._align_pair_stats(
                x,
                stats["q01"],
                stats["q99"],
                reduce_min_max=True,
                force_reduce_horizon=reduce_horizon_stats,
            )
            scale = q99 - q01 + self.eps
            return (x - q01) / scale * 2.0 - 1.0
        elif mode == "min_max":
            mn, mx = self._align_pair_stats(
                x,
                stats["min"],
                stats["max"],
                reduce_min_max=True,
                force_reduce_horizon=reduce_horizon_stats,
            )
            scale = mx - mn + self.eps
            return (x - mn) / scale * 2.0 - 1.0
        else:  # mean_std
            mean, std = self._align_pair_stats(
                x,
                stats["mean"],
                stats["std"],
                reduce_min_max=False,
                force_reduce_horizon=reduce_horizon_stats,
            )
            return (x - mean) / (std + self.eps)

    def _denormalize(
        self, x: np.ndarray, stats: dict, mode: str
    ) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if mode == "q99":
            q01, q99 = self._align_pair_stats(x, stats["q01"], stats["q99"], reduce_min_max=True)
            scale = q99 - q01 + self.eps
            return (x + 1.0) / 2.0 * scale + q01
        elif mode == "min_max":
            mn, mx = self._align_pair_stats(x, stats["min"], stats["max"], reduce_min_max=True)
            scale = mx - mn + self.eps
            return (x + 1.0) / 2.0 * scale + mn
        else:  # mean_std
            mean, std = self._align_pair_stats(x, stats["mean"], stats["std"], reduce_min_max=False)
            return x * (std + self.eps) + mean

    @staticmethod
    def _align_pair_stats(
        x: np.ndarray,
        left: Any,
        right: Any,
        *,
        reduce_min_max: bool,
        force_reduce_horizon: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Align possibly horizon-shaped stats to ``x``.

        Existing sharded trajectory stats may be saved as ``[32, D]``. When a run
        changes ``action_horizon`` to e.g. 16, per-step stats no longer
        broadcast. In that case use a horizon-reduced per-dimension statistic.
        Some fields, notably action targets, also need horizon-reduced stats
        even when shapes match: per-step q01/q99 can be near-zero for sparse
        yaw/sideways dimensions and explode normalized labels after a data mix
        change.
        """
        l_arr = np.asarray(left, dtype=np.float32)
        r_arr = np.asarray(right, dtype=np.float32)
        if (
            force_reduce_horizon
            and x.ndim >= 2
            and l_arr.ndim >= 2
            and l_arr.shape[-1] == x.shape[-1]
        ):
            if reduce_min_max:
                return l_arr.min(axis=0), r_arr.max(axis=0)
            return l_arr.mean(axis=0), r_arr.mean(axis=0)
        if l_arr.shape == x.shape or l_arr.ndim == 1:
            return l_arr, r_arr
        if x.ndim >= 2 and l_arr.ndim >= 2 and l_arr.shape[-1] == x.shape[-1]:
            if reduce_min_max:
                return l_arr.min(axis=0), r_arr.max(axis=0)
            return l_arr.mean(axis=0), r_arr.mean(axis=0)
        return l_arr, r_arr
