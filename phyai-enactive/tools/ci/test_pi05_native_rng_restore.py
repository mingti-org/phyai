"""Real native Checkpoint restore with tiny local CPU state, no full model."""

import random

import numpy as np
import pytest
import torch

from tools.ci.pi05_native_rng_restore import require_native_rng_restore


def restore_small_rng(cpu_state, *, omit_rng=False):
    from torch.distributed.checkpoint.state_dict import StateDictOptions
    from rlinf.hybrid_engines.fsdp.strategy.checkpoint import Checkpoint
    from rlinf.hybrid_engines.fsdp.utils import FSDPVersion

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    checkpoint = Checkpoint(model, optimizer, [], StateDictOptions(), FSDPVersion.FSDP, checkpoint_format="local_shard")
    state = {
        "fsdp_version": FSDPVersion.FSDP.value,
        "model": model.state_dict(),
        "optimizers": optimizer.state_dict(),
        "lr_schedulers": [],
    }
    if not omit_rng:
        state["rng"] = {"cpu": cpu_state, "random": random.getstate(), "numpy": np.random.get_state()}
        if torch.cuda.is_available():
            state["rng"]["cuda"] = torch.cuda.get_rng_state()
    checkpoint.load_state_dict(state)


@pytest.mark.parametrize("omit_rng", [False, True])
def test_real_native_checkpoint_cannot_silently_skip_rng(tmp_path, omit_rng):
    pytest.importorskip("rlinf")
    pytest.importorskip("torchdata")
    from rlinf.hybrid_engines.fsdp.strategy.checkpoint import Checkpoint

    saved = torch.get_rng_state()
    original = Checkpoint.load_state_dict
    try:
        if omit_rng:
            with pytest.raises(ValueError, match="actual native RNG"):
                with require_native_rng_restore(tmp_path, data_loader=None, rank=0, world_size=8):
                    restore_small_rng(saved, omit_rng=True)
        else:
            with require_native_rng_restore(tmp_path, data_loader=None, rank=0, world_size=8):
                restore_small_rng(saved)
            assert torch.equal(saved, torch.get_rng_state())
        assert Checkpoint.load_state_dict is original
    finally:
        torch.set_rng_state(saved)


def test_stateful_loader_missing_rng_file_fails_before_owner(tmp_path):
    pytest.importorskip("rlinf")
    stateful = pytest.importorskip("torchdata.stateful_dataloader")
    loader = stateful.StatefulDataLoader([1, 2])
    with pytest.raises(ValueError, match="requires rng.pt"):
        with require_native_rng_restore(tmp_path, data_loader=loader, rank=0, world_size=8):
            pytest.fail("Missing stateful RNG was admitted")


def test_stateful_loader_rng_rank_count_is_checked(tmp_path):
    pytest.importorskip("rlinf")
    stateful = pytest.importorskip("torchdata.stateful_dataloader")
    loader = stateful.StatefulDataLoader([1, 2])
    torch.save([{}], tmp_path / "rng.pt")
    with pytest.raises(ValueError, match="rank count"):
        with require_native_rng_restore(tmp_path, data_loader=loader, rank=0, world_size=8):
            pytest.fail("Wrong rank count was admitted")
