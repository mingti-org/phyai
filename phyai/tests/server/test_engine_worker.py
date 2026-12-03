"""Tests for Engine worker device binding helpers."""

from __future__ import annotations

import pytest

from phyai.server.engine_worker import worker_device_target


@pytest.mark.parametrize(
    ("target", "device_index", "expected"),
    (
        ("cuda", 2, "cuda:2"),
        ("cuda:0", 2, "cuda:2"),
        ("cuda:7", 0, "cuda:0"),
        ("xpu", 1, "xpu:1"),
        ("xpu:0", 2, "xpu:2"),
        ("cpu", 3, "cpu"),
    ),
)
def test_worker_device_target_uses_placement_index(target, device_index, expected):
    assert worker_device_target(target, device_index) == expected
