"""Exercise publication success and failure agreement with two real CPU ranks."""

import gc
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FullyShardedDataParallel, fully_shard
from torch.nn.parallel import DistributedDataParallel

from enactive.core.checkpoint.training_callbacks import (
    CheckpointArtifactFinalizerCallback,
    DDPCheckpointConsistencyCallback,
    VLACheckpointMetadataCallback,
)
from enactive.modeling.models.conditioned.component_schema import (
    CONDITIONED_GENERATOR_MODEL_TYPE,
    build_conditioned_generator_component_manifest,
)
from enactive.modeling.models.conditioned.training_checkpoint import (
    ConditionedGeneratorComponentFinalizerCallback,
    ConditionedGeneratorComponentManifestCallback,
)


def _checkpoint_callback_worker(rank: int, root: str) -> None:
    root = Path(root)
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{root / 'rendezvous'}", rank=rank, world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        _exercise_checkpoint_callbacks(rank, root)
    finally:
        # DDP/FSDP objects can keep Gloo groups alive through reference cycles.
        # Release them before teardown so Gloo joins its workers while Python
        # can still service tensor finalizers that need the GIL.
        gc.collect()
        torch.distributed.destroy_process_group()


def _exercise_checkpoint_callbacks(rank: int, root: Path) -> None:
    state = SimpleNamespace(is_world_process_zero=rank == 0, global_step=1)
    args = SimpleNamespace(output_dir=str(root / "missing"), should_save=rank == 0)
    manifest = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta", action_horizon=4,
    )
    callbacks = (
        VLACheckpointMetadataCallback(metadata_payload={}, manifest_payload={}),
        CheckpointArtifactFinalizerCallback(),
        ConditionedGeneratorComponentManifestCallback(manifest),
        ConditionedGeneratorComponentFinalizerCallback(),
    )
    for callback in callbacks:
        try:
            callback.on_save(args, state, object())
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            if rank == 1:
                assert "failed on peer ranks" in str(exc), str(exc)
        else:
            raise AssertionError(f"Rank {rank} did not observe {type(callback).__name__} failure")

    # Each node's local writer must publish even when it is not global rank zero.
    args = SimpleNamespace(output_dir=str(root / f"node-{rank}"), should_save=True)
    checkpoint = Path(args.output_dir) / "checkpoint-1"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text(json.dumps({
        "model_type": CONDITIONED_GENERATOR_MODEL_TYPE,
        "trajectory_representation": "step_delta", "action_horizon": 4,
        "generator_cfg": {"action_horizon": 4},
    }))
    save_file({"weight": torch.ones(1)}, str(checkpoint / "model.safetensors"))
    control = object()
    for callback in callbacks[2:]:
        assert callback.on_save(args, state, control) is control
    assert (checkpoint / "component_manifest.json").is_file()

    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    model = DistributedDataParallel(model)
    consistency = DDPCheckpointConsistencyCallback()
    writes = []
    write_marker = consistency._write_marker

    def record_write(args, state):
        writes.append(rank)
        write_marker(args, state)

    consistency._write_marker = record_write
    args = SimpleNamespace(output_dir=str(root / "shared"), should_save=rank == 0)
    assert consistency.on_save(args, state, control, model=model) is control
    assert writes == ([0] if rank == 0 else [])
    if rank == 0:
        (root / "file-parent").write_text("not a directory")
    torch.distributed.barrier()
    args.output_dir = str(root / "file-parent")
    try:
        consistency.on_save(args, state, control, model=model)
    except (OSError, RuntimeError) as exc:
        if rank == 1:
            assert "failed on peer ranks" in str(exc)
    else:
        raise AssertionError(f"Rank {rank} missed consistency marker publication failure")

    # Replicated parameters must still reject actual rank divergence.
    args.output_dir = str(root / "divergent")
    with torch.no_grad():
        model.module.weight.add_(rank)
    try:
        consistency.validate_model_consistency(args, state, model)
    except RuntimeError as exc:
        assert "ranks have diverged" in str(exc)
    else:
        raise AssertionError(f"Rank {rank} accepted divergent DDP parameters")

    # A single root FSDP wrapper owns different parameter shards per rank.
    # Exercise both physical wrapper types without relying on launch flags.
    for fsdp_version in (1, 2):
        sharded = torch.nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            sharded.weight.copy_(torch.arange(16).reshape(4, 4))
        if fsdp_version == 1:
            sharded = FullyShardedDataParallel(sharded, device_id=torch.device("cpu"), use_orig_params=True)
            local = sharded.module.weight.detach()
        else:
            fully_shard(sharded, mesh=init_device_mesh("cpu", (2,)))
            local = sharded.weight.to_local().detach()
        assert local.numel() == 8
        assert local.sum().item() == (28 if rank == 0 else 92)
        args.output_dir = str(root / f"fsdp-{fsdp_version}")
        assert consistency.validate_model_consistency(args, state, sharded)
        assert consistency.on_save(args, state, control, model=sharded) is control
        if rank == 0:
            assert (Path(args.output_dir) / "checkpoint-1" / consistency.MARKER_FILENAME).is_file()


def test_checkpoint_callbacks_share_failure_and_node_local_writer_contract(tmp_path):
    torch.multiprocessing.spawn(_checkpoint_callback_worker, args=(str(tmp_path),), nprocs=2, join=True)
