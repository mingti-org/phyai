import json
from pathlib import Path

import numpy as np
import torch
from transformers import BatchFeature

from enactive.core.common.navigation_normalization import (
    NavigationNormalization, NormalizationSelection, select_normalization,
    normalize_state, normalize_action, denormalize_action,
)

RELPOSE_KEY = "drone_relative_pose_understander_to_generator"
ACTION_NORM_MODE_FIELD = "navigation_action_norm_mode"


class TaskNormalizer:
    """One immutable task selection; owns no model or episode-global buffers."""

    action_norm_mode = "q99"
    reduce_action_horizon_stats = True
    trajectory_representation = "step_delta"

    def __init__(self, selection: NormalizationSelection, *, device="cpu", dtype=torch.float64):
        self.selection = selection
        self.device, self.dtype = device, dtype
        stats = selection.stats
        self.state_min = torch.tensor(stats.state_min, device=device, dtype=dtype)
        self.state_max = torch.tensor(stats.state_max, device=device, dtype=dtype)
        self.action_q01 = torch.tensor(stats.action_q01, device=device, dtype=dtype)
        self.action_q99 = torch.tensor(stats.action_q99, device=device, dtype=dtype)

    def normalize_action_input(self, action_input: BatchFeature) -> BatchFeature:
        state = action_input["state"].clone()
        state[..., :4] = normalize_state(state[..., :4], self.state_min, self.state_max)
        return BatchFeature({**action_input, "state": state})

    def normalize_action_prefix(self, actions) -> np.ndarray:
        value = torch.as_tensor(actions, device=self.device, dtype=self.dtype)
        if value.ndim != 2 or value.shape[-1] != 4 or not torch.isfinite(value).all():
            raise ValueError("Navigation RTC prefix must be finite [prefix,4]")
        return normalize_action(value, self.action_q01, self.action_q99).float().cpu().numpy()

    def denormalize_action_pred(self, value: torch.Tensor) -> torch.Tensor:
        # Decode in statistics precision even when the model emits bf16 values.
        return denormalize_action(value.to(dtype=self.dtype), self.selection.stats.action_q01, self.selection.stats.action_q99)

    @property
    def history_action_bounds(self):
        return self.action_q01, self.action_q99


class BatchTaskNormalizer:
    """Open-loop batch with an independent, fixed selection for every row."""

    def __init__(self, normalizers):
        self.normalizers = tuple(normalizers)
        if not self.normalizers:
            raise ValueError("Navigation normalization requires a nonempty batch")
        self.history_action_bounds = (
            torch.stack([item.action_q01 for item in self.normalizers])[:, None, :],
            torch.stack([item.action_q99 for item in self.normalizers])[:, None, :],
        )

    def for_index(self, index: int) -> TaskNormalizer:
        return self.normalizers[index]

    def denormalize_action_pred(self, value: torch.Tensor) -> torch.Tensor:
        if value.shape[0] != len(self.normalizers):
            raise ValueError("Navigation normalization batch size does not match actions")
        return torch.stack([
            item.denormalize_action_pred(value[index])
            for index, item in enumerate(self.normalizers)
        ])


class NavigationNormalizers:
    """Load the source once; each request explicitly selects a complete pair."""

    def __init__(self, checkpoint, *, normalization_path=None, normalization_task=None):
        root = Path(checkpoint)
        self.source = "file" if normalization_path else "checkpoint"
        if normalization_path:
            path = Path(normalization_path).expanduser()
        else:
            manifest = json.loads((root / "checkpoint_manifest.json").read_text())
            filename = manifest.get("normalization_file")
            if not filename:
                raise ValueError("Navigation evaluation requires checkpoint normalization or normalization_path")
            path = root / filename
        self.source_path = str(path.resolve())
        self.table = NavigationNormalization.load(path)
        self.explicit_task = normalization_task
        if normalization_task is not None and normalization_task not in self.table.tasks:
            raise ValueError(f"Explicit normalization task {normalization_task!r} absent from {self.table.tasks}")

    def for_task(self, task: str, *, device="cpu", dtype=torch.float64) -> TaskNormalizer:
        selection = select_normalization(self.table, task, explicit_task=self.explicit_task,
                                         source=self.source, source_path=self.source_path)
        return TaskNormalizer(selection, device=device, dtype=dtype)

    def for_batch(self, tasks, *, device="cpu") -> BatchTaskNormalizer:
        return BatchTaskNormalizer(self.for_task(task, device=device) for task in tasks)


def uses_task_normalization(checkpoint: str | Path) -> bool:
    """Select the normalization ABI declared by the checkpoint sidecar."""
    root = Path(checkpoint)
    manifest_path = root / "checkpoint_manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text())
    filename = manifest.get("normalization_file")
    if filename is None:
        return False
    payload = json.loads((root / filename).read_text())
    if payload.get("schema") != "navigation_normalization_v1":
        return False
    NavigationNormalization.from_dict(payload)
    return True


def load_legacy_navigation_sidecar(metadata_file: Path) -> dict | None:
    candidates = [
        metadata_file.parent / "normalization.json",
        metadata_file.parent / "meta" / "normalization.json",
    ]
    if metadata_file.parent.name == "meta":
        candidates.append(metadata_file.parent.parent / "normalization.json")
    for candidate in candidates:
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            stats = payload.get("DRONE") or payload.get("drone")
            if isinstance(stats, dict):
                return stats
    return None


class MetadataNormalizer:
    """Encapsulate metadata-driven state/action normalization.

    Supports both min_max and q99 (quantile) normalization for actions.
    State normalization always uses min_max (state range is well-behaved).
    """

    def __init__(
        self,
        metadata_file: str | Path,
        device: str = "cpu",
        dtype=torch.float64,
        action_norm_mode: str | None = None,
        trajectory_representation: str = "step_delta",
        reduce_action_horizon_stats: bool = False,
    ):
        metadata_file = Path(metadata_file)
        with open(metadata_file, "r") as f:
            meta = json.load(f)

        stats_state = meta["drone"]["statistics"]["state"]["drone"]
        action_stats_all = meta["drone"]["statistics"]["action"]
        traj_repr = str(trajectory_representation).strip().lower()
        if traj_repr not in ("step_delta", "chunk_anchor"):
            traj_repr = "step_delta"
        primary_action_key = "abs_pose" if traj_repr == "chunk_anchor" else "delta_pose"
        stats_action = action_stats_all.get(primary_action_key)
        if not isinstance(stats_action, dict):
            fallback_key = "delta_pose" if primary_action_key == "abs_pose" else "abs_pose"
            stats_action = action_stats_all.get(fallback_key)
        if not isinstance(stats_action, dict):
            raise KeyError(
                f"Cannot find action stats for '{primary_action_key}' in metadata action statistics."
            )

        # Checkpoints carry the exact per-step training stats in a neutral
        # sidecar file. vla_metadata.json may contain reduced 4D action stats
        # for model-side auxiliary losses, but eval denormalization must use
        # the same horizon-shaped q01/q99 stats that normalized the targets.
        sidecar_stats = load_legacy_navigation_sidecar(metadata_file)
        if isinstance(sidecar_stats, dict):
            sidecar_action = sidecar_stats.get("action")
            if isinstance(sidecar_action, dict) and sidecar_action.get("q01") is not None and sidecar_action.get("q99") is not None:
                stats_action = sidecar_action
            sidecar_state = sidecar_stats.get("state")
            if isinstance(sidecar_state, dict) and sidecar_state.get("min") is not None and sidecar_state.get("max") is not None:
                stats_state = sidecar_state

        state_stats_all = meta.get("drone", {}).get("statistics", {}).get("state", {})
        relpose_stats = None
        if isinstance(state_stats_all, dict):
            relpose_stats = state_stats_all.get(RELPOSE_KEY)

        if not isinstance(relpose_stats, dict):
            relpose_stats = {}

        self.action_norm_mode = meta.get(ACTION_NORM_MODE_FIELD, "q99") if action_norm_mode is None else action_norm_mode
        if self.action_norm_mode not in ("q99", "min_max"):
            raise ValueError(f"Invalid navigation action normalization mode {self.action_norm_mode!r}")
        self.trajectory_representation = traj_repr
        self.action_stats_key = primary_action_key
        self.reduce_action_horizon_stats = bool(reduce_action_horizon_stats)

        self.state_min = self._to_tensor(stats_state["min"], device=device, dtype=dtype)
        self.state_max = self._to_tensor(stats_state["max"], device=device, dtype=dtype)

        # Action stats: load both min/max and q01/q99
        action_min = self._to_tensor(stats_action["min"], device=device, dtype=dtype)
        action_max = self._to_tensor(stats_action["max"], device=device, dtype=dtype)
        action_q01 = self._to_tensor(stats_action["q01"], device=device, dtype=dtype)
        action_q99 = self._to_tensor(stats_action["q99"], device=device, dtype=dtype)
        if self.reduce_action_horizon_stats:
            action_min, action_max = self._reduce_pair_stats(action_min, action_max, reduce_min_max=True)
            action_q01, action_q99 = self._reduce_pair_stats(action_q01, action_q99, reduce_min_max=True)
        self.action_min = action_min
        self.action_max = action_max
        self.action_q01 = action_q01
        self.action_q99 = action_q99

        relpose_min = relpose_stats.get("min", stats_state.get("min"))
        relpose_max = relpose_stats.get("max", stats_state.get("max"))
        self.relpose_state_min = self._to_tensor(relpose_min, device=device, dtype=dtype)
        self.relpose_state_max = self._to_tensor(relpose_max, device=device, dtype=dtype)
        self.device = device
        self.dtype = dtype

    @staticmethod
    def _to_tensor(arr, device, dtype):
        return torch.as_tensor(arr, device=device, dtype=dtype)

    @staticmethod
    def _reduce_pair_stats(left: torch.Tensor, right: torch.Tensor, *, reduce_min_max: bool):
        if left.ndim >= 2 and right.ndim >= 2 and left.shape[-1] == right.shape[-1]:
            if reduce_min_max:
                return left.amin(dim=0), right.amax(dim=0)
            return left.mean(dim=0), right.mean(dim=0)
        return left, right

    def override_action_stats(self, stats_action: dict):
        """Override action stats after construction, e.g. from checkpoint config."""
        required = ("min", "max", "q01", "q99")
        missing = [key for key in required if key not in stats_action]
        if missing:
            raise KeyError(f"Action stats override missing required key(s): {missing}")
        action_min = self._to_tensor(stats_action["min"], device=self.device, dtype=self.dtype)
        action_max = self._to_tensor(stats_action["max"], device=self.device, dtype=self.dtype)
        action_q01 = self._to_tensor(stats_action["q01"], device=self.device, dtype=self.dtype)
        action_q99 = self._to_tensor(stats_action["q99"], device=self.device, dtype=self.dtype)
        if self.reduce_action_horizon_stats:
            action_min, action_max = self._reduce_pair_stats(action_min, action_max, reduce_min_max=True)
            action_q01, action_q99 = self._reduce_pair_stats(action_q01, action_q99, reduce_min_max=True)
        self.action_min = action_min
        self.action_max = action_max
        self.action_q01 = action_q01
        self.action_q99 = action_q99

    @staticmethod
    def _min_max_norm(x, min_v, max_v):
        diff = max_v - min_v
        mask = diff > 1e-6
        safe_denom = torch.where(mask, diff, torch.ones_like(diff))
        norm_x = (x - min_v) / safe_denom * 2 - 1
        norm_x = torch.where(mask, norm_x, torch.zeros_like(norm_x))
        return torch.clamp(norm_x, -1, 1)

    @staticmethod
    def _min_max_denorm(x, min_v, max_v):
        return (torch.clamp(x, -1, 1) + 1) / 2 * (max_v - min_v) + min_v

    @staticmethod
    def _q99_denorm(x, q01, q99):
        """Inverse of q99 normalization: normalized = 2 * (x - q01) / (q99 - q01) - 1
        => x = (normalized + 1) / 2 * (q99 - q01) + q01
        Note: output is NOT clamped — values outside [-1,1] map to outside [q01,q99], which is valid."""
        return (x + 1) / 2 * (q99 - q01) + q01

    def normalize_action_input(self, action_input: BatchFeature) -> BatchFeature:
        """Normalize first 4 state dims to [-1,1]; preserve other fields."""
        state = action_input["state"]  # (B, T, 64)
        state_norm = state.clone()
        state_norm[..., :4] = self._min_max_norm(state_norm[..., :4], self.state_min, self.state_max)
        payload = dict(action_input)
        payload["state"] = state_norm
        return BatchFeature(payload)

    def normalize_action_prefix(self, actions) -> np.ndarray:
        """Normalize a physical prefix as the first rows of a new action chunk."""

        value = torch.as_tensor(actions, device=self.device, dtype=self.dtype)
        if value.ndim != 2 or value.shape[-1] != self.action_q01.shape[-1]:
            raise ValueError(
                "Navigation RTC action prefix must have shape "
                f"[prefix, {self.action_q01.shape[-1]}], got {tuple(value.shape)}"
            )
        if not torch.isfinite(value).all():
            raise ValueError("Navigation RTC action prefix must contain only finite values")

        if self.action_norm_mode == "q99":
            low, high = self.action_q01, self.action_q99
        else:
            low, high = self.action_min, self.action_max
        if low.ndim >= 2:
            if low.shape[0] < value.shape[0]:
                raise ValueError(
                    "Navigation RTC prefix is longer than checkpoint action statistics: "
                    f"prefix={value.shape[0]} stats={low.shape[0]}"
                )
            low = low[: value.shape[0]]
            high = high[: value.shape[0]]
        scale = high - low
        active = scale.abs() > 1e-6
        safe_scale = torch.where(active, scale, torch.ones_like(scale))
        normalized = (value - low) / safe_scale * 2 - 1
        normalized = torch.where(active, normalized, value)
        if self.action_norm_mode != "q99":
            normalized = torch.clamp(normalized, -1, 1)
        return normalized.detach().to(dtype=torch.float32).cpu().numpy()

    def denormalize_action_pred(self, action_pred: torch.Tensor) -> torch.Tensor:
        """Map model action_pred from [-1,1] back to physical units."""
        if self.action_norm_mode == "q99":
            return self._q99_denorm(action_pred, self.action_q01, self.action_q99)
        else:
            return self._min_max_denorm(action_pred, self.action_min, self.action_max)
