"""Shared understander frame sampling strategies.

The sampler is intentionally backend-agnostic: it only consumes trajectory
states, a current/base index, and a config. map trajectory and sharded trajectory can
therefore share the same frame-index and geometry-aware policies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import hashlib
from numbers import Integral, Real
from typing import Any

import numpy as np


@dataclass(frozen=True)
class UnderstanderSamplingConfig:
    mode: str = "frame_ebbinghaus"
    num_frames: int = 10
    k: float = 3.0
    gamma: float = 0.08
    stride: int = 8
    window_frames: int | None = None
    distance_metric: str = "xy_arc"
    include_start: bool = True
    include_current: bool = True
    pad_mode: str = "boundary"
    seed: int = 42
    recent_m: float = 3.0
    interval_seconds: float = 1.0
    choices: list[dict[str, Any]] = field(default_factory=list)
    k_range: list[float] | tuple[float, float] | None = None
    gamma_range: list[float] | tuple[float, float] | None = None
    stride_range: list[int] | tuple[int, int] | None = None
    recent_m_range: list[float] | tuple[float, float] | None = None
    debug: dict[str, Any] = field(default_factory=dict)


@dataclass
class UnderstanderSample:
    indices: np.ndarray
    frame_gaps: np.ndarray
    pose_delta: np.ndarray | None = None
    debug: dict[str, Any] = field(default_factory=dict)


FRAME_EBBINGHAUS = "frame_ebbinghaus"
FRAME_UNIFORM = "frame_uniform"
ARC_EBBINGHAUS = "arc_ebbinghaus"
ARC_EQFAR = "arc_eqfar"
LATEST = "latest"
RANDOM_GLOBAL = "random_global"
TEMPORAL_DECAY = "temporal_decay"
REPLAN_SPARSE = "replan_sparse"
WEIGHTED_MIXED = "weighted_mixed"
TIMESTAMP_UNIFORM = "timestamp"
SUPPORTED_MODES = {
    FRAME_EBBINGHAUS,
    FRAME_UNIFORM,
    ARC_EBBINGHAUS,
    ARC_EQFAR,
    LATEST,
    RANDOM_GLOBAL,
    TEMPORAL_DECAY,
    REPLAN_SPARSE,
    WEIGHTED_MIXED,
    TIMESTAMP_UNIFORM,
}


def sample_timestamp_history_indices(
    timestamps: Any,
    *,
    num_frames: int,
    interval_seconds: float,
) -> np.ndarray:
    """Select causal history by elapsed time, oldest first and current last.

    The input contains one episode's observations through the current sample.
    A target before the first observation repeats that boundary observation;
    otherwise it selects the most recent observation at or before the target.
    """
    return _sample_timestamp_uniform_indices(
        timestamps, num_frames=num_frames, interval_seconds=interval_seconds
    )


def sample_history_indices(
    *,
    timestamps: Any = None,
    current_index: int | None = None,
    max_length: int | None = None,
    states: np.ndarray | None = None,
    config: dict[str, Any] | UnderstanderSamplingConfig | str | None = None,
    num_frames: int | None = None,
) -> np.ndarray:
    """Select one causal history for navigation and physical observations.

    ``timestamp`` uses elapsed-time targets. The other modes reuse the existing
    frame/pose sampler over the observations supplied in ``timestamps``. This
    keeps camera and proprio consumers on one committed index vector while
    retaining the navigation sampler's established defaults.
    """
    cfg = normalize_understander_sampling_config(config, num_frames=num_frames)
    times = None
    if timestamps is not None:
        times = np.asarray(timestamps, dtype=np.float64)
        if times.ndim != 1 or not times.size or not np.all(np.isfinite(times)):
            raise ValueError("understander sampling timestamps must be a nonempty finite one-dimensional sequence")
        if np.any(times[1:] < times[:-1]):
            raise ValueError("understander sampling timestamps must be monotonically nondecreasing")
    if str(cfg.mode).strip().lower() == TIMESTAMP_UNIFORM:
        if times is None:
            raise ValueError("timestamp sampling requires actual observation timestamps")
        return _sample_timestamp_uniform_indices(
            times, num_frames=int(cfg.num_frames), interval_seconds=float(cfg.interval_seconds)
        )
    if times is not None:
        current_index = len(times) - 1 if current_index is None else current_index
        max_length = len(times) if max_length is None else max_length
    if current_index is None or max_length is None:
        raise ValueError("Frame sampling requires current_index and max_length")
    return sample_understander_indices(
        current_index=current_index,
        max_length=max_length,
        states=states,
        config=cfg,
    )


def _sample_timestamp_uniform_indices(
    timestamps: Any,
    *,
    num_frames: int,
    interval_seconds: float,
) -> np.ndarray:
    if isinstance(num_frames, bool) or not isinstance(num_frames, Integral) or num_frames <= 0:
        raise ValueError("num_frames must be a positive integer")
    if (
        isinstance(interval_seconds, bool)
        or not isinstance(interval_seconds, Real)
        or not np.isfinite(interval_seconds)
        or interval_seconds <= 0
    ):
        raise ValueError("interval_seconds must be a positive finite number")
    times = np.asarray(timestamps, dtype=np.float64)
    if times.ndim != 1 or not times.size or not np.all(np.isfinite(times)):
        raise ValueError("history timestamps must be a nonempty finite one-dimensional sequence")
    if np.any(times[1:] < times[:-1]):
        raise ValueError("history timestamps must be monotonically nondecreasing")
    # Resolve representational equality at regular sampling boundaries, e.g.
    # 0.3 - 0.2 < 0.1 in float64, without admitting a later physical frame.
    targets = np.nextafter(times[-1], np.inf) - (
        np.arange(int(num_frames) - 1, -1, -1) * float(interval_seconds)
    )
    targets = np.nextafter(targets, np.inf)
    indices = np.searchsorted(times, targets, side="right") - 1
    indices = np.clip(indices, 0, len(times) - 1).astype(np.int64)
    indices[-1] = len(times) - 1
    return indices


def _weighted_mixed_choice_probabilities(
    cfg: UnderstanderSamplingConfig,
) -> np.ndarray:
    mode = str(cfg.mode).strip().lower()
    choices = list(cfg.choices or [])
    if not choices:
        raise ValueError("understander_sampling weighted_mixed mode requires a non-empty choices list")

    weights: list[float] = []
    for index, choice in enumerate(choices):
        if not isinstance(choice, dict):
            raise ValueError(f"understander_sampling.choices[{index}] must be a mapping")
        child_payload = dict(choice)
        child_payload.pop("weight", None)
        child_config = normalize_understander_sampling_config(child_payload)
        if str(child_config.mode).strip().lower() == TIMESTAMP_UNIFORM:
            raise ValueError("weighted_mixed supports frame/pose sampling choices; timestamp sampling requires a separate time axis")
        if mode == WEIGHTED_MIXED and "weight" not in choice:
            raise ValueError(
                "weighted_mixed requires an explicit weight for every choice; "
                f"missing understander_sampling.choices[{index}].weight"
            )
        raw_weight = choice.get("weight", 1.0)
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise ValueError(f"understander_sampling.choices[{index}].weight must be a finite non-negative number")
        weight = float(raw_weight)
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError(f"understander_sampling.choices[{index}].weight must be a finite non-negative number")
        weights.append(weight)

    probabilities = np.asarray(weights, dtype=np.float64)
    total = float(probabilities.sum())
    if total <= 0.0:
        raise ValueError("understander_sampling choice weights must have a positive sum")
    return probabilities / total


def normalize_understander_sampling_config(
    value: dict[str, Any] | UnderstanderSamplingConfig | str | None,
    *,
    num_frames: int | None = None,
) -> UnderstanderSamplingConfig:
    if isinstance(value, UnderstanderSamplingConfig):
        cfg = value
    elif value is None:
        cfg = UnderstanderSamplingConfig()
    elif isinstance(value, str):
        cfg = UnderstanderSamplingConfig(mode=value)
    elif isinstance(value, dict):
        payload = dict(value)
        allowed = {f.name for f in UnderstanderSamplingConfig.__dataclass_fields__.values()}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(
                "understander_sampling contains unsupported field(s): "
                f"{unknown}"
            )
        cfg = UnderstanderSamplingConfig(**payload)
    else:
        raise TypeError(f"Unsupported understander sampling config: {type(value)!r}")

    if num_frames is not None:
        cfg = replace(cfg, num_frames=num_frames)

    mode = _sampling_mode(cfg.mode)
    _sampling_integer(cfg.num_frames, field="num_frames", minimum=1)
    _sampling_number(cfg.k, field="k", minimum=0.0)
    _sampling_number(cfg.gamma, field="gamma", minimum=0.0)
    _sampling_integer(cfg.stride, field="stride", minimum=1)
    if cfg.window_frames is not None:
        _sampling_integer(cfg.window_frames, field="window_frames", minimum=1)
    _sampling_number(cfg.recent_m, field="recent_m", minimum=0.0)
    _sampling_number(cfg.interval_seconds, field="interval_seconds", minimum=0.0)
    _sampling_integer(cfg.seed, field="seed")
    for field_name in ("include_start", "include_current"):
        if not isinstance(getattr(cfg, field_name), bool):
            raise ValueError(f"understander_sampling.{field_name} must be a boolean")
    if not cfg.include_current:
        raise ValueError(
            "understander_sampling.include_current must be true because the shared "
            "pose-delta and frame-gap contract anchors the last frame to current"
        )
    if cfg.distance_metric != "xy_arc":
        raise ValueError("understander_sampling.distance_metric must be 'xy_arc'")
    if cfg.pad_mode != "boundary":
        raise ValueError("understander_sampling.pad_mode must be 'boundary'")
    if not isinstance(cfg.choices, list):
        raise ValueError("understander_sampling.choices must be a list")
    if not isinstance(cfg.debug, Mapping):
        raise ValueError("understander_sampling.debug must be a mapping")
    _validate_sampling_range(cfg.k_range, field="k_range", integer=False, minimum=0.0)
    _validate_sampling_range(cfg.gamma_range, field="gamma_range", integer=False, minimum=0.0)
    _validate_sampling_range(cfg.stride_range, field="stride_range", integer=True, minimum=1.0)
    _validate_sampling_range(cfg.recent_m_range, field="recent_m_range", integer=False, minimum=0.0)
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"understander_sampling.mode must be one of {sorted(SUPPORTED_MODES)}, got {cfg.mode!r}")
    if mode == TIMESTAMP_UNIFORM and float(cfg.interval_seconds) <= 0.0:
        raise ValueError("understander_sampling.interval_seconds must be positive for timestamp mode")
    if mode == FRAME_UNIFORM and cfg.window_frames is None:
        raise ValueError("understander_sampling.window_frames is required for frame_uniform mode")
    if mode != FRAME_UNIFORM and cfg.window_frames is not None:
        raise ValueError("understander_sampling.window_frames is only supported for frame_uniform mode")
    if mode == WEIGHTED_MIXED:
        _weighted_mixed_choice_probabilities(cfg)
    return cfg


def _sampling_mode(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("understander_sampling.mode must be a string")
    return value.strip().lower()


def _sampling_integer(value: Any, *, field: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"understander_sampling.{field} must be an integer")
    parsed = int(value)
    if minimum is not None and parsed < minimum:
        raise ValueError(f"understander_sampling.{field} must be at least {minimum}")
    return parsed


def _sampling_number(value: Any, *, field: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"understander_sampling.{field} must be a finite number")
    parsed = float(value)
    if not np.isfinite(parsed):
        raise ValueError(f"understander_sampling.{field} must be a finite number")
    if minimum is not None and parsed < minimum:
        raise ValueError(f"understander_sampling.{field} must be at least {minimum:g}")
    return parsed


def _validate_sampling_range(
    value: Any,
    *,
    field: str,
    integer: bool,
    minimum: float,
) -> None:
    if value is None:
        return
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(
            f"understander_sampling.{field} must contain exactly two values"
        )
    for endpoint in value:
        if integer:
            parsed = float(_sampling_integer(endpoint, field=field))
        else:
            parsed = _sampling_number(endpoint, field=field)
        if parsed < minimum:
            raise ValueError(
                f"understander_sampling.{field} endpoints must be at least {minimum:g}"
            )


def _ebbinghaus_positions(count: int, k: float) -> np.ndarray:
    if count <= 1:
        return np.array([1.0], dtype=np.float64)
    t = np.arange(count, dtype=np.float64) / float(count - 1)
    if abs(float(k)) < 1e-8:
        return t
    return (1.0 - np.exp(-float(k) * t)) / (1.0 - np.exp(-float(k)))


def _sample_frame_ebbinghaus(current_index: int, count: int, k: float) -> np.ndarray:
    if count <= 1:
        return np.array([current_index], dtype=np.int64)
    mapped = _ebbinghaus_positions(count, k)
    indices = np.round(mapped * int(current_index)).astype(np.int64)
    indices[0] = 0
    indices[-1] = int(current_index)
    return np.sort(indices)


def _sample_latest(current_index: int, count: int) -> np.ndarray:
    if count <= 1:
        return np.array([current_index], dtype=np.int64)
    indices = np.arange(int(current_index) - int(count) + 1, int(current_index) + 1)
    return np.clip(indices, 0, int(current_index)).astype(np.int64)


def _sample_frame_uniform(current_index: int, count: int, window_frames: int) -> np.ndarray:
    """Sample a fixed record span, rounding offsets to nearest even integers.

    The span is measured in observation records, not elapsed seconds. Preserve
    the full window before clipping to the episode boundary so early requests
    repeat the initial observation instead of compressing the sampling window.
    """
    if count <= 1:
        return np.array([current_index], dtype=np.int64)
    offsets = np.rint(np.linspace(window_frames, 0, count)).astype(np.int64)
    return np.maximum(int(current_index) - offsets, 0)


def _sample_replan_sparse(current_index: int, count: int, stride: int) -> np.ndarray:
    if count <= 1:
        return np.array([current_index], dtype=np.int64)
    step = max(1, int(stride))
    offsets = np.arange(int(count) - 1, -1, -1, dtype=np.int64) * step
    indices = int(current_index) - offsets
    return np.clip(indices, 0, int(current_index)).astype(np.int64)


def _stable_rng(
    *,
    seed: int,
    current_index: int,
    max_length: int,
    states: np.ndarray | None,
) -> np.random.Generator:
    """Return a deterministic per-sample RNG.

    The sharded trajectory backend calls the same index function separately for
    images, states, and raw frame indices.  A global RNG would desynchronize
    those fields, so randomized sampling must be a pure function of the sample.
    """
    parts = [
        np.asarray([int(seed), int(current_index), int(max_length)], dtype=np.int64).tobytes()
    ]
    states4 = _as_state4(states)
    if states4 is not None and states4.size:
        safe_current = max(0, min(int(current_index), states4.shape[0] - 1))
        key_states = np.stack([states4[0], states4[safe_current]], axis=0)
        parts.append(np.round(key_states * 1000.0).astype(np.int64).tobytes())
    digest = hashlib.blake2b(b"".join(parts), digest_size=8).digest()
    stable_seed = int.from_bytes(digest, byteorder="little", signed=False) & 0xFFFFFFFF
    return np.random.default_rng(stable_seed)


def _sample_random_global(current_index: int, count: int, rng: np.random.Generator) -> np.ndarray:
    if count <= 1:
        return np.array([current_index], dtype=np.int64)
    pool = np.arange(int(current_index) + 1, dtype=np.int64)
    replace = pool.size < int(count)
    indices = rng.choice(pool, size=int(count), replace=replace)
    return np.sort(indices.astype(np.int64))


def _sample_temporal_decay(
    current_index: int,
    count: int,
    gamma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if count <= 1:
        return np.array([current_index], dtype=np.int64)
    pool = np.arange(int(current_index) + 1, dtype=np.int64)
    age = int(current_index) - pool.astype(np.float64)
    g = max(0.0, float(gamma))
    weights = np.exp(-g * age)
    weights = weights / max(float(weights.sum()), 1e-12)
    replace = pool.size < int(count)
    indices = rng.choice(pool, size=int(count), replace=replace, p=weights)
    return np.sort(indices.astype(np.int64))


def _as_state4(states: np.ndarray | None) -> np.ndarray | None:
    if states is None:
        return None
    arr = np.asarray(states)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return None
    out = np.zeros((arr.shape[0], 4), dtype=np.float64)
    out[:, : min(4, arr.shape[1])] = arr[:, : min(4, arr.shape[1])]
    return out


def _sample_arc_ebbinghaus(
    *,
    current_index: int,
    max_length: int,
    states: np.ndarray,
    count: int,
    k: float,
) -> np.ndarray:
    current_index = int(max(0, min(current_index, max_length - 1)))
    history = _as_state4(states)
    if history is None or history.shape[0] <= current_index:
        return _sample_frame_ebbinghaus(current_index, count, k)
    history = history[: current_index + 1]
    if count <= 1:
        return np.array([current_index], dtype=np.int64)

    xy = history[:, :2]
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(step)])
    total = float(arc[-1])
    if total <= 1e-8:
        return _sample_frame_ebbinghaus(current_index, count, k)

    target_s = _ebbinghaus_positions(count, k) * total
    indices = np.searchsorted(arc, target_s, side="left").astype(np.int64)
    indices = np.clip(indices, 0, current_index)

    # Choose nearest of left/right arc neighbors.
    for i, idx in enumerate(indices):
        if 0 < idx <= current_index:
            left = idx - 1
            if abs(arc[left] - target_s[i]) <= abs(arc[idx] - target_s[i]):
                indices[i] = left
    indices[0] = 0
    indices[-1] = current_index
    return np.maximum.accumulate(indices).astype(np.int64)


def _sample_arc_eqfar(
    *,
    current_index: int,
    max_length: int,
    states: np.ndarray,
    count: int,
    k: float,
    recent_m: float,
) -> np.ndarray:
    """arc_ebbinghaus with equalised far region.

    Keep the arc_ebbinghaus frames inside the last ``recent_m`` metres of
    travelled arc (preserves recency exactly), and re-place the remaining
    FAR-region budget at EQUAL arc-length spacing over ``[0, total - recent_m]``
    (minimises the far max-gap at ~zero recency cost). Pose-only, deterministic,
    strictly causal -- a strict route-coverage refinement of arc_ebbinghaus.
    Returns indices WITHOUT inclusion flags; ``_apply_inclusion_flags`` anchors
    start/current afterward.
    """
    current_index = int(max(0, min(current_index, max_length - 1)))
    base = _sample_arc_ebbinghaus(
        current_index=current_index, max_length=max_length, states=states, count=count, k=k
    )
    history = _as_state4(states)
    if history is None or history.shape[0] <= current_index or count <= 1:
        return base
    history = history[: current_index + 1]
    xy = history[:, :2]
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    total = float(arc[-1])
    if total <= 1e-8:
        return base

    cutoff = total - float(recent_m)
    if cutoff <= 0.0:
        return base  # whole walked route is within recent_m; nothing to equalise

    # Keep arc_ebbinghaus's recent-window slots VERBATIM (recency identical, same
    # count incl. duplicates); re-place only the SAME number of far slots at equal
    # arc spacing. Returns EXACTLY `count` indices (duplicates allowed to fill the
    # budget, like every other sampler) -- the collator requires a fixed K.
    arc_at_base = arc[np.minimum(base, current_index)]
    recent_slots = base[arc_at_base >= cutoff]
    n_far = int(count) - int(recent_slots.size)
    if n_far <= 0:
        return base
    far_idx = np.empty(n_far, dtype=np.int64)
    for j, t in enumerate(np.linspace(0.0, cutoff, n_far)):
        ii = int(np.searchsorted(arc, t, side="left"))
        cand = [c for c in (ii - 1, ii) if 0 <= c <= current_index and arc[c] <= cutoff + 1e-9]
        if not cand:
            cand = [int(np.clip(ii, 0, current_index))]
        far_idx[j] = min(cand, key=lambda c: abs(arc[c] - t))
    out = np.concatenate([far_idx, recent_slots]).astype(np.int64)
    out.sort()
    return out


def _range_float(value: Any, rng: np.random.Generator) -> float | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        lo, hi = float(value[0]), float(value[1])
        if hi < lo:
            lo, hi = hi, lo
        return float(rng.uniform(lo, hi))
    raise ValueError("understander sampling float range must contain exactly two values")


def _range_int(value: Any, rng: np.random.Generator) -> int | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        lo, hi = int(value[0]), int(value[1])
        if hi < lo:
            lo, hi = hi, lo
        return int(rng.integers(lo, hi + 1))
    raise ValueError("understander sampling integer range must contain exactly two values")


def _materialize_ranges(payload: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    out = dict(payload)
    k = _range_float(out.get("k_range"), rng)
    if k is not None:
        out["k"] = k
    gamma = _range_float(out.get("gamma_range"), rng)
    if gamma is not None:
        out["gamma"] = gamma
    stride = _range_int(out.get("stride_range"), rng)
    if stride is not None:
        out["stride"] = stride
    recent_m = _range_float(out.get("recent_m_range"), rng)
    if recent_m is not None:
        out["recent_m"] = recent_m
    return out


def _choose_weighted_mixed_config(
    cfg: UnderstanderSamplingConfig,
    rng: np.random.Generator,
) -> dict[str, Any]:
    choices = list(cfg.choices or [])
    probabilities = _weighted_mixed_choice_probabilities(cfg)
    idx = int(rng.choice(np.arange(len(choices)), p=probabilities))
    child = dict(choices[idx])
    child.pop("weight", None)
    child.setdefault("num_frames", int(cfg.num_frames))
    child.setdefault("include_start", bool(cfg.include_start))
    child.setdefault("seed", int(cfg.seed) + idx + 1)
    return _materialize_ranges(child, rng)


def _apply_inclusion_flags(
    indices: np.ndarray,
    *,
    current_index: int,
    cfg: UnderstanderSamplingConfig,
) -> np.ndarray:
    out = np.asarray(indices, dtype=np.int64).copy()
    if bool(cfg.include_start) and out.size:
        out[0] = 0
    if out.size:
        out[-1] = int(current_index)
    return np.sort(out).astype(np.int64)


def _sample_indices_for_config(
    *,
    current_index: int,
    max_length: int,
    states: np.ndarray | None,
    cfg: UnderstanderSamplingConfig,
    depth: int = 0,
) -> np.ndarray:
    if depth > 4:
        raise ValueError("understander_sampling weighted_mixed nesting is too deep")
    mode = str(cfg.mode).strip().lower()
    count = int(cfg.num_frames)
    rng = _stable_rng(
        seed=int(cfg.seed),
        current_index=int(current_index),
        max_length=int(max_length),
        states=states,
    )

    if mode == WEIGHTED_MIXED:
        child_cfg = normalize_understander_sampling_config(_choose_weighted_mixed_config(cfg, rng), num_frames=count)
        return _sample_indices_for_config(
            current_index=current_index,
            max_length=max_length,
            states=states,
            cfg=child_cfg,
            depth=depth + 1,
        )
    if mode == FRAME_EBBINGHAUS:
        indices = _sample_frame_ebbinghaus(current_index, count, float(cfg.k))
    elif mode == FRAME_UNIFORM:
        indices = _sample_frame_uniform(current_index, count, int(cfg.window_frames))
    elif mode == ARC_EBBINGHAUS:
        indices = _sample_arc_ebbinghaus(
            current_index=current_index,
            max_length=max_length,
            states=states,
            count=count,
            k=float(cfg.k),
        )
    elif mode == ARC_EQFAR:
        indices = _sample_arc_eqfar(
            current_index=current_index,
            max_length=max_length,
            states=states,
            count=count,
            k=float(cfg.k),
            recent_m=float(cfg.recent_m),
        )
    elif mode == LATEST:
        indices = _sample_latest(current_index, count)
    elif mode == RANDOM_GLOBAL:
        indices = _sample_random_global(current_index, count, rng)
    elif mode == TEMPORAL_DECAY:
        indices = _sample_temporal_decay(current_index, count, float(cfg.gamma), rng)
    elif mode == REPLAN_SPARSE:
        indices = _sample_replan_sparse(current_index, count, int(cfg.stride))
    else:
        raise ValueError(
            "understander_sampling.mode must be one of "
            f"{sorted(SUPPORTED_MODES)}, got {cfg.mode!r}"
        )
    return _apply_inclusion_flags(indices, current_index=current_index, cfg=cfg)


def sample_understander_indices(
    *,
    current_index: int,
    max_length: int,
    states: np.ndarray | None = None,
    config: dict[str, Any] | UnderstanderSamplingConfig | str | None = None,
    num_frames: int | None = None,
) -> np.ndarray:
    cfg = normalize_understander_sampling_config(config, num_frames=num_frames)
    if str(cfg.mode).strip().lower() == TIMESTAMP_UNIFORM:
        raise ValueError("timestamp sampling requires sample_history_indices(timestamps=...)")
    max_length = int(max_length)
    if max_length <= 0:
        return np.zeros((int(cfg.num_frames),), dtype=np.int64)
    current_index = int(max(0, min(int(current_index), max_length - 1)))
    indices = _sample_indices_for_config(
        current_index=current_index,
        max_length=max_length,
        states=states,
        cfg=cfg,
    )

    return np.clip(indices.astype(np.int64), 0, max_length - 1)


def build_understander_sample(
    *,
    current_index: int,
    max_length: int,
    states: np.ndarray | None = None,
    config: dict[str, Any] | UnderstanderSamplingConfig | str | None = None,
    num_frames: int | None = None,
) -> UnderstanderSample:
    indices = sample_understander_indices(
        current_index=current_index,
        max_length=max_length,
        states=states,
        config=config,
        num_frames=num_frames,
    )
    frame_gaps = indices.astype(np.int64) - int(indices[-1]) if indices.size else indices.astype(np.int64)
    pose_delta = None
    states4 = _as_state4(states)
    if states4 is not None and indices.size:
        from enactive.core.common.trajectory_ops import compute_understander_pose_delta_local

        clipped = np.clip(indices, 0, states4.shape[0] - 1)
        pose_delta = compute_understander_pose_delta_local(states4[clipped].astype(np.float32))
    cfg = normalize_understander_sampling_config(config, num_frames=num_frames)
    return UnderstanderSample(
        indices=indices,
        frame_gaps=frame_gaps.astype(np.int64),
        pose_delta=pose_delta,
        debug={"mode": cfg.mode, "k": float(cfg.k), "distance_metric": "xy_arc"},
    )
