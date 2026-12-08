"""Shared isolation for the CPU contract suite."""

from __future__ import annotations

import importlib.util
import socket
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack

import pytest


@pytest.fixture
def reserve_tcp_port() -> Iterator[Callable[[], int]]:
    """Reserve ports for reusable test listeners without opening listeners.

    Keep it bound so a scheduler's ephemeral allocation cannot take it between
    discovery and startup. SO_REUSEADDR permits the test HTTP server and port
    probe to bind explicitly; a live listener still excludes other listeners.
    """
    with ExitStack() as sockets:
        def reserve() -> int:
            reservation = sockets.enter_context(socket.socket())
            reservation.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            reservation.bind(("127.0.0.1", 0))
            return reservation.getsockname()[1]

        yield reserve


@pytest.fixture(autouse=True)
def _isolate_training_precision_environment(monkeypatch) -> None:
    """TrainingArguments writes its precision to the process environment."""

    monkeypatch.delenv("ACCELERATE_MIXED_PRECISION", raising=False)


@pytest.fixture
def ue_follower_yaw_tolerance(monkeypatch) -> float:
    """Supply follower configuration for parent-only UE wire/camera tests.

    Native profile contents are tested separately against the optional private
    NavBench checkout; these tests exercise observation routing and lifecycle.
    """
    tolerance = 5.0
    monkeypatch.setattr(
        "enactive.runtime.simulator.ue._load_standard_follower_yaw_tolerance_deg",
        lambda: tolerance,
    )
    return tolerance


@pytest.fixture(autouse=True)
def _isolate_cpu_contracts_from_optional_deepspeed(monkeypatch) -> None:
    """Do not let an optional DeepSpeed install affect CPU-only contracts."""

    if importlib.util.find_spec("accelerate") is None:
        return

    import accelerate.utils.other as accelerate_other

    monkeypatch.setattr(accelerate_other, "is_deepspeed_available", lambda: False)


@pytest.fixture(autouse=True)
def _destroy_leaked_process_group(request):
    """Keep one-test distributed fixtures from poisoning later CPU contracts."""
    if "fsdp_process_group" in request.fixturenames:
        # The integration fixture owns setup/teardown across multiple tests.
        yield
        return
    def cleanup() -> None:
        distributed = sys.modules.get("torch.distributed")
        if distributed is not None and distributed.is_available() and distributed.is_initialized():
            distributed.destroy_process_group()

    cleanup()
    yield
    cleanup()
