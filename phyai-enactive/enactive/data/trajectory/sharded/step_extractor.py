"""Layer 2: Step extraction — base class, FieldExtractor, and offset helper."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Literal

import numpy as np

from enactive.core.common.understander_sampling import sample_understander_indices
from enactive.data.trajectory.sharded.episode_loader import EpisodeData

# ---------------------------------------------------------------------------
# Index function type + offset helper
# ---------------------------------------------------------------------------

IndicesFn = Callable[..., list[int]]
"""Signature: ``(step_index, episode_length[, episode]) -> list[int]``.

Returned indices may be out of bounds — FieldExtractor handles padding
according to FieldSpec.pad_mode.
"""


def _offset_indices(offsets: list[int], step_index: int, L: int) -> list[int]:
    return [step_index + delta for delta in offsets]


def offset(offsets: list[int]) -> IndicesFn:
    """Build an index function from a list of offsets relative to step_index.

    Examples::

        offset([0])             # current frame
        offset([-2, 0, 6])     # step_index-2, step_index, step_index+6
        offset(list(range(0, 32, 2)))  # stride-2 for 16 frames
    """

    return partial(_offset_indices, offsets)


def _ebbinghaus_indices(count: int, steepness: float, step_index: int, L: int) -> list[int]:
    if count <= 1:
        return [step_index]
    positions = np.arange(count, dtype=np.float64) / (count - 1)
    mapped = (1.0 - np.exp(-steepness * positions)) / (1.0 - np.exp(-steepness))
    indices = np.round(mapped * step_index).astype(int)
    indices[0] = 0
    indices[-1] = step_index
    return sorted(indices.tolist())


def ebbinghaus(count: int, k: float = 3.0) -> IndicesFn:
    """Build an index function using Ebbinghaus forgetting curve sampling.

    Samples *count* frame indices from [0, step_index], dense near
    step_index (current frame) and sparse near the episode start.

    Args:
        count: Number of frames to sample.
        k: Steepness parameter. Higher = more concentrated near current frame.
    """

    return partial(_ebbinghaus_indices, count, k)


def _understander_history_indices(
    count: int,
    config: dict[str, Any] | str | None,
    state_key: str,
    step_index: int,
    L: int,
    episode: EpisodeData | None = None,
) -> list[int]:
    states = None
    episode_length = getattr(episode, "length", L) if episode is not None else L
    safe_length = max(1, int(episode_length))
    safe_current = max(0, min(int(step_index), safe_length - 1))
    if episode is not None and state_key in episode.keys():
        states = episode.frames(state_key, list(range(safe_current + 1)))
    indices = sample_understander_indices(
        current_index=safe_current,
        max_length=safe_length,
        states=states,
        config=config,
        num_frames=count,
    )
    return indices.astype(int).tolist()


def understander_sampling_indices(
    count: int,
    *,
    config: dict[str, Any] | str | None = None,
    state_key: str = "observation.state",
) -> IndicesFn:
    """Build an understander index function shared with map execution.

    Frame-based modes ignore ``episode`` and reproduce the historical
    Ebbinghaus-by-frame schedule. Geometry-aware modes read ``state_key`` from
    the current episode and sample the same Ebbinghaus curve over path arc
    length instead of raw frame index.
    """

    return partial(_understander_history_indices, count, config, state_key)


def _call_indices_fn(
    indices_fn: IndicesFn,
    step_index: int,
    episode_length: int,
    episode: EpisodeData,
) -> list[int]:
    if isinstance(indices_fn, partial) and indices_fn.func is _understander_history_indices:
        return indices_fn(step_index, episode_length, episode)
    code = getattr(indices_fn, "__code__", None)
    if code is not None and int(getattr(code, "co_argcount", 2)) >= 3:
        return indices_fn(step_index, episode_length, episode)
    return indices_fn(step_index, episode_length)


# ---------------------------------------------------------------------------
# FieldSpec
# ---------------------------------------------------------------------------

PadMode = Literal["boundary", "zero"]


@dataclass
class FieldSpec:
    """Declarative specification for one output field.

    Args:
        name: Output key name in the returned dict.
        source_key: Key in :class:`EpisodeData` to read from.
        indices_fn: ``(step_index, episode_length[, episode]) -> list[int]``.
            Returned indices may be out of bounds.
        columns: Optional slice applied to the **last** axis of ndarray
            results. Ignored for string fields.
        pad_mode: How to handle out-of-bound indices.
            - ``"boundary"``: use the first/last frame's value (clamp).
            - ``"zero"``: fill with zeros (ndarray) or empty string (str).
    """

    name: str
    source_key: str
    indices_fn: IndicesFn = field(default_factory=lambda: offset([0]))
    columns: slice | None = None
    pad_mode: PadMode = "boundary"


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class StepExtractor(ABC):
    """Abstract step extractor. Subclass and implement ``__call__`` for full
    flexibility."""

    @abstractmethod
    def __call__(
        self, episode: EpisodeData, step_index: int
    ) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# FieldExtractor
# ---------------------------------------------------------------------------


class FieldExtractor(StepExtractor):
    """Declarative step extractor driven by a list of :class:`FieldSpec`.

    Automatically includes ``episode_index``, ``step_index``, and
    ``episode_length`` in every output dict.  For each field spec:

    1. Compute raw indices via ``spec.indices_fn(step_index, L)``
    2. Handle out-of-bounds indices according to ``spec.pad_mode``
    3. Call ``episode.frames(spec.source_key, valid_indices)``
    4. Fill padded positions
    5. Apply ``spec.columns`` if set
    6. Store under ``spec.name``

    Optional ``index_fields`` expose clipped frame indices for downstream
    temporal features without requiring a separate extractor.
    """

    def __init__(
        self, fields: list[FieldSpec], *, index_fields: dict[str, IndicesFn] | None = None,
    ) -> None:
        self.fields = fields
        self.index_fields = dict(index_fields or {})

    def __call__(
        self, episode: EpisodeData, step_index: int
    ) -> dict[str, Any]:
        L = episode.length
        result: dict[str, Any] = {
            "episode_index": episode.episode_index,
            "step_index": step_index,
            "episode_length": L,
        }

        ep_keys = episode.keys()
        for spec in self.fields:
            if spec.source_key not in ep_keys:
                continue
            raw_indices = _call_indices_fn(spec.indices_fn, step_index, L, episode)
            data = self._fetch_with_padding(episode, spec, raw_indices, L)
            if spec.columns is not None and isinstance(data, np.ndarray):
                data = data[..., spec.columns]
            result[spec.name] = data

        for out_name, indices_fn in self.index_fields.items():
            raw = _call_indices_fn(indices_fn, step_index, L, episode)
            result[out_name] = np.asarray(
                [max(0, min(int(i), L - 1)) for i in raw], dtype=np.int64,
            )
        return result

    # -- internal -----------------------------------------------------------

    @staticmethod
    def _fetch_with_padding(
        episode: EpisodeData,
        spec: FieldSpec,
        raw_indices: list[int],
        L: int,
    ) -> np.ndarray | list[str]:
        """Fetch frames, handling out-of-bound indices per pad_mode."""
        if spec.pad_mode == "boundary":
            # Clamp to [0, L-1]
            clamped = [max(0, min(i, L - 1)) for i in raw_indices]
            return episode.frames(spec.source_key, clamped)

        # pad_mode == "zero"
        # Split into valid vs oob positions
        valid_mask = [(0 <= i < L) for i in raw_indices]
        valid_indices = [i for i, ok in zip(raw_indices, valid_mask) if ok]

        if not valid_indices:
            # All oob — need a single probe to determine shape/type
            probe = episode.frames(spec.source_key, [max(0, min(raw_indices[0], L - 1))])
            if isinstance(probe, list):
                return [""] * len(raw_indices)
            else:
                row_shape = probe.shape[1:]
                return np.zeros((len(raw_indices), *row_shape), dtype=probe.dtype)

        fetched = episode.frames(spec.source_key, valid_indices)

        if isinstance(fetched, list):
            # String field
            out: list[str] = []
            vi = 0
            for ok in valid_mask:
                if ok:
                    out.append(fetched[vi])
                    vi += 1
                else:
                    out.append("")
            return out
        else:
            # Ndarray field
            row_shape = fetched.shape[1:]
            out_arr = np.zeros(
                (len(raw_indices), *row_shape), dtype=fetched.dtype
            )
            vi = 0
            for pos, ok in enumerate(valid_mask):
                if ok:
                    out_arr[pos] = fetched[vi]
                    vi += 1
            return out_arr


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    from enactive.data.trajectory.sharded.data_types.vln_ce import VLN_CE_FIELDS
    from enactive.data.trajectory.sharded.episode_loader import LeRobotEpisodeLoader

    DATA_PATH = os.environ.get("ENACTIVE_SMOKE_DATA_PATH")
    if not DATA_PATH:
        raise SystemExit("Set ENACTIVE_SMOKE_DATA_PATH to a LeRobot VLN-CE dataset root.")
    loader = LeRobotEpisodeLoader(DATA_PATH)
    ep = loader.load_episode(0)
    print(f"Episode 0: length={ep.length}")

    # --- FieldExtractor with VLN_CE_FIELDS ---
    extractor = FieldExtractor(VLN_CE_FIELDS)

    step = extractor(ep, step_index=10)
    print("\n--- Step 10 ---")
    for k, v in step.items():
        if isinstance(v, np.ndarray):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
        elif isinstance(v, list):
            print(f"  {k}: {[s[:40] + '...' if len(s) > 40 else s for s in v]}")
        else:
            print(f"  {k}: {v!r}")

    # edge: step_index=0, offsets [-4,-3,-2,-1,0] test boundary padding
    step0 = extractor(ep, step_index=0)
    print("\n--- Step 0 (video boundary pad at start) ---")
    print(f"  video shape: {step0['video'].shape}")

    # edge: near end, action offsets [0,2,...,30] test boundary padding
    step_end = extractor(ep, step_index=60)
    print("\n--- Step 60 (action boundary pad at end) ---")
    print(f"  action shape: {step_end['action'].shape}")

    # --- zero pad mode test ---
    zero_fields = [
        FieldSpec("state", "observation.state", offset([-2, -1, 0, 1]),
                  pad_mode="zero"),
        FieldSpec("task", "task", offset([-1, 0]),
                  pad_mode="zero"),
    ]
    zero_ext = FieldExtractor(zero_fields)
    step_z = zero_ext(ep, step_index=0)
    print("\n--- Zero pad test (step_index=0, offsets include -2,-1) ---")
    print(f"  state: shape={step_z['state'].shape}")
    print(f"  state[0] (oob, should be zeros): {step_z['state'][0]}")
    print(f"  state[1] (oob, should be zeros): {step_z['state'][1]}")
    print(f"  state[2] (valid, frame 0): {step_z['state'][2]}")
    print(f"  task: {step_z['task']}")

    ep.close()
    print("\nSmoke test passed!")
