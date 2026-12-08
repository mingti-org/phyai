"""Validate dataset image operations before any DataLoader worker starts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


def validate_device_image_processing(dataset: Any, *, device: torch.device | str) -> None:
    """Visit only known dataset/transform links, never samples or episode caches."""
    pending = [dataset]
    visited: set[int] = set()
    target = torch.device(device)
    while pending:
        current = pending.pop()
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))
        if isinstance(current, Mapping):
            pending.extend(current.values())
            continue
        if isinstance(current, (list, tuple)):
            pending.extend(current)
            continue
        validate = getattr(current, "validate_image_device", None)
        if callable(validate):
            validate(target)
        for name in ("dataset", "datasets", "components", "base_dataset", "transforms", "transform"):
            child = getattr(current, name, None)
            if child is not None:
                pending.append(child)
