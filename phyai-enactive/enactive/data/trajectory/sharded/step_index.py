"""Explicit training anchors with complete episodes available to extractors."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def load_step_index(path: str | Path, episode_lengths: np.ndarray) -> np.ndarray:
    """Read sorted unique (episode ordinal, frame) pairs bound to source lengths."""
    lengths = np.asarray(episode_lengths, dtype=np.int64)
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"anchors", "episode_lengths"}:
            raise ValueError("step_index requires anchors and episode_lengths arrays")
        pairs = data["anchors"]
        saved_lengths = data["episode_lengths"]
    if (saved_lengths.ndim != 1 or saved_lengths.dtype.kind not in "iu"
            or not np.array_equal(saved_lengths, lengths)):
        raise ValueError("step_index episode lengths do not match the source")
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu" or not len(pairs):
        raise ValueError("step_index requires nonempty integer anchors[N,2]")
    pairs = pairs.astype(np.int64)
    episode, frame = pairs.T
    if np.any(episode < 0) or np.any(episode >= len(lengths)):
        raise ValueError("step_index episode out of bounds")
    if np.any(frame < 0) or np.any(frame >= lengths[episode]):
        raise ValueError("step_index frame out of bounds")
    if len(pairs) > 1 and not np.all(
        (episode[1:] > episode[:-1])
        | ((episode[1:] == episode[:-1]) & (frame[1:] > frame[:-1]))
    ):
        raise ValueError("step_index anchors must be sorted and unique")
    return pairs


def step_index_identity(path: str | Path | None) -> dict[str, str] | None:
    if path is None:
        return None
    return {"sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def selected_step_count(path: str | Path | None, lengths: np.ndarray) -> int:
    return len(load_step_index(path, lengths)) if path is not None else int(np.sum(lengths))
