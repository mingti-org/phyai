"""Explicit process-RNG pairing for cross-implementation training experiments.

This utility imports no Enactive runtime and can be used by an isolated native
control. It changes no model, dtype, optimizer, or per-sample RNG contract.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch

_SCHEMA = "paired-training-rng.v1"
_MAX_SEED = (1 << 63) - 1


def _seed(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _MAX_SEED:
        raise ValueError(f"{name} must be an integer in [0, {_MAX_SEED}]")
    return value


def paired_rng_config(*, initialization_seed: int, training_seed: int) -> dict:
    """Validate the explicit protocol before starting distributed workers."""
    return {
        "schema": _SCHEMA,
        "initialization_seed": _seed(initialization_seed, "initialization_seed"),
        "training_seed": _seed(training_seed, "training_seed"),
    }


def _fingerprint() -> dict:
    def digest(tensor):
        return hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()

    numpy_state = np.random.get_state()
    numpy_bytes = numpy_state[1].tobytes() + repr((numpy_state[0], *numpy_state[2:])).encode()
    result = {
        "cpu_initial_seed": torch.initial_seed(),
        "cpu_sha256": digest(torch.get_rng_state()),
        "python_sha256": hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
        "numpy_sha256": hashlib.sha256(numpy_bytes).hexdigest(),
    }
    # Diagnostics must not initialize CUDA in a CPU-only reference process.
    if torch.cuda.is_initialized():
        result["cuda_sha256"] = [digest(state) for state in torch.cuda.get_rng_state_all()]
    return result


def _seed_process(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (1 << 32))
    torch.manual_seed(seed)
    # manual_seed_all is lazy when CUDA has not been initialized. This preserves
    # CPU-only utility use and also pairs subsequent CUDA initialization.
    torch.cuda.manual_seed_all(seed)


class PairedTrainingRNG:
    """Separate common construction RNG from rank-specific fresh training RNG.

    Call before_model_construction once, and before_first_training_step at the
    forward boundary. After any successful exact restore, call
    after_checkpoint_restore before the next training step. Restored state always
    wins; this controller never reseeds subsequent steps or a resumed stream.
    """

    def __init__(
        self,
        *,
        initialization_seed: int,
        training_seed: int,
        rank: int,
        world_size: int,
        report_path: str | Path | None = None,
    ):
        self.config = paired_rng_config(initialization_seed=initialization_seed, training_seed=training_seed)
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise ValueError("rank must be an integer")
        if isinstance(world_size, bool) or not isinstance(world_size, int) or not 0 <= rank < world_size:
            raise ValueError("rank must be within a positive world_size")
        _seed(training_seed + rank, "training_seed + rank")
        self.rank = rank
        self.world_size = world_size
        self.report_path = Path(report_path) if report_path is not None else None
        self._constructed = False
        self._started = False

    @classmethod
    def from_config(cls, config, *, rank: int, world_size: int, report_path=None):
        if config.get("schema") != _SCHEMA:
            raise ValueError("Unsupported paired training RNG schema")
        if set(config) != {"schema", "initialization_seed", "training_seed"}:
            raise ValueError("Unexpected paired training RNG fields")
        return cls(
            initialization_seed=config["initialization_seed"],
            training_seed=config["training_seed"],
            rank=rank,
            world_size=world_size,
            report_path=report_path,
        )

    def checkpoint_contract(self) -> dict:
        return {**self.config, "world_size": self.world_size, "training_rank_rule": "training_seed + rank"}

    def _record(self, phase: str, *, before: dict, seed: int | None) -> None:
        if self.report_path is None:
            return
        record = {
            "phase": phase,
            "rank": self.rank,
            "contract": self.checkpoint_contract(),
            "seed_applied": seed,
            "before": before,
            "after": _fingerprint(),
        }
        with self.report_path.open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    def before_model_construction(self) -> None:
        if self._constructed or self._started:
            raise RuntimeError("Model initialization RNG may be applied only once before training")
        before = _fingerprint() if self.report_path is not None else {}
        _seed_process(self.config["initialization_seed"])
        self._constructed = True
        self._record("model_construction", before=before, seed=self.config["initialization_seed"])

    def before_first_training_step(self) -> None:
        if not self._constructed:
            raise RuntimeError("Model construction must precede training RNG setup")
        if self._started:
            return
        before = _fingerprint() if self.report_path is not None else {}
        seed = self.config["training_seed"] + self.rank
        _seed_process(seed)
        self._started = True
        self._record("fresh_training", before=before, seed=seed)

    def after_checkpoint_restore(self) -> None:
        if not self._constructed:
            raise RuntimeError("Cannot restore RNG before model construction")
        # Native checkpoint loading already restored Python/NumPy/CPU/CUDA RNG.
        # Mark the forward boundary as initialized; never replace that state.
        before = _fingerprint() if self.report_path is not None else {}
        self._started = True
        self._record("checkpoint_restored", before=before, seed=None)
