"""Cheap prefix replay while retaining Trainer's native batch skipping."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SkippedSample:
    """A reference advanced without loading its payload; never model input."""


@dataclass
class ResumeCollator:
    collator: object

    def __call__(self, features):
        skipped = [isinstance(feature, SkippedSample) for feature in features]
        if any(skipped):
            if not all(skipped):
                raise RuntimeError("Resume prefix ended inside a batch")
            return {}
        return self.collator(features)


def worker_skip_samples(counts, batch_size, batches, *, drop_last=False):
    """Replay ordered DataLoader worker dispatch, including exhausted workers."""
    remaining = list(map(int, counts))
    skipped = [0] * len(remaining)
    cursor = 0
    for _ in range(int(batches)):
        for _ in remaining:
            worker = cursor % len(remaining)
            cursor += 1
            count = min(batch_size, remaining[worker])
            if count and (not drop_last or count == batch_size):
                break
        else:
            raise ValueError("Resume prefix exceeds the worker batch budget")
        remaining[worker] -= count
        skipped[worker] += count
    return skipped
