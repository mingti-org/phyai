"""Require actual native checkpoint RNG restoration for opt-in paired runs."""

from contextlib import contextmanager
from pathlib import Path


def _validate_rng(rng):
    import torch
    from rlinf.scheduler.worker.worker import Worker

    required = {"cpu", "numpy", "random"}
    if Worker.torch_platform.is_available():
        required.add(Worker.torch_device_type)
    if not isinstance(rng, dict) or not required.issubset(rng):
        raise ValueError(f"Paired resume requires actual native RNG state: {sorted(required)}")
    # Native setters validate numpy/Python state without maintaining a second parser.
    cpu = rng["cpu"]
    if not isinstance(cpu, torch.Tensor) or cpu.dtype != torch.uint8 or cpu.ndim != 1:
        raise ValueError("Paired resume requires a valid CPU RNG tensor")


@contextmanager
def require_native_rng_restore(load_path, *, data_loader, rank, world_size):
    """Observe the real checkpoint owner; do not parse or copy large checkpoints.

    This temporary process-local hook is limited to the dedicated CI workers'
    synchronous restore call. It never replaces tensors or restores RNG itself.
    """
    import torch
    from torchdata.stateful_dataloader import StatefulDataLoader
    from rlinf.hybrid_engines.fsdp.strategy.checkpoint import Checkpoint

    if isinstance(data_loader, StatefulDataLoader):
        path = Path(load_path) / "rng.pt"
        if not path.is_file():
            raise ValueError("Paired StatefulDataLoader resume requires rng.pt")
        states = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(states, list) or len(states) != world_size or not 0 <= rank < world_size:
            raise ValueError("Paired rng.pt rank count differs from the runtime world size")
        _validate_rng(states[rank])

    original = Checkpoint.load_state_dict
    restored = False

    def checked(checkpoint, state):
        nonlocal restored
        _validate_rng(state.get("rng"))
        result = original(checkpoint, state)
        restored = True
        return result

    Checkpoint.load_state_dict = checked
    try:
        yield
        if not restored:
            raise ValueError("Paired resume did not execute the native checkpoint RNG restore")
    finally:
        Checkpoint.load_state_dict = original
