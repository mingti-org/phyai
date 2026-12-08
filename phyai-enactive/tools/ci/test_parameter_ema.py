from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import pytest
from transformers import TrainingArguments

from enactive.training.sft.parameter_ema import (
    EMA_FSDP_PARTITION_ALGORITHM,
    EMA_METADATA_FILENAME,
    EMA_SHARD_FILENAME_TEMPLATE,
    EMA_STATE_FILENAME,
    ParameterEMA,
)
from enactive.training.sft.runtime_config import TrainerRuntimeConfig
from enactive.training.sft.vla_trainer import VLACoTrainer


class _DistributedEMAModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.large = torch.nn.Parameter(torch.arange(24, dtype=torch.float32).reshape(6, 4) / 10)
        self.medium = torch.nn.Parameter(torch.arange(15, dtype=torch.float32).reshape(5, 3) / 10)
        self.small = torch.nn.Parameter(torch.arange(4, dtype=torch.float32))


def _distributed_ema_worker(rank: int, world_size: int, init_file: str, checkpoint_dir: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model = _DistributedEMAModel()
        initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        ema = ParameterEMA(model, decay=0.5, rank=rank, world_size=world_size)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(2.0)
        expected = {}
        for name, parameter in model.named_parameters():
            expected[name] = initial[name].clone().mul_(0.5).add_(parameter.detach(), alpha=0.5)
        ema.update(model, step=1)
        for name, shadow in ema.shadow.items():
            torch.testing.assert_close(shadow, expected[name])

        ema.save_shard(checkpoint_dir)
        dist.barrier()
        if rank == 0:
            ema.save_metadata(checkpoint_dir, state_sidecars_present=True)
        dist.barrier()

        restored = ParameterEMA(model, decay=0.5, rank=rank, world_size=world_size)
        restored.load(checkpoint_dir, expected_step=1)
        for name in ema.shadow:
            torch.testing.assert_close(restored.shadow[name], ema.shadow[name], rtol=0.0, atol=0.0)

        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        restored.copy_to(model)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, expected[name], rtol=0.0, atol=0.0)
    finally:
        dist.destroy_process_group()


class _FSDPLocalShardModel(torch.nn.Module):
    def __init__(self, rank: int) -> None:
        super().__init__()
        self.shared = torch.nn.Parameter(torch.arange(rank + 2, dtype=torch.float32) + rank * 10)
        self.rank_sparse = torch.nn.Parameter(
            torch.empty(0, dtype=torch.float32)
            if rank == 0
            else torch.arange(3, dtype=torch.float32) + 20
        )


def _fsdp_local_ema_worker(rank: int, world_size: int, init_file: str, checkpoint_dir: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model = _FSDPLocalShardModel(rank)
        initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        ema = ParameterEMA(
            model,
            decay=0.5,
            rank=rank,
            world_size=world_size,
            fsdp_local_shards=True,
        )
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(4.0)
        expected = {
            name: initial[name].mul(0.5).add(parameter.detach(), alpha=0.5)
            for name, parameter in model.named_parameters()
        }
        ema.update(model, step=1)
        ema.save_shard(checkpoint_dir)
        dist.barrier()
        if rank == 0:
            ema.save_metadata(checkpoint_dir, state_sidecars_present=True)
        dist.barrier()

        restored = ParameterEMA(
            model,
            decay=0.5,
            rank=rank,
            world_size=world_size,
            fsdp_local_shards=True,
        )
        restored.load(checkpoint_dir, expected_step=1)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        restored.copy_to(model)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, expected[name], rtol=0.0, atol=0.0)
    finally:
        dist.destroy_process_group()


def test_parameter_ema_updates_in_fp32_and_round_trips_exact_sidecar(tmp_path: Path) -> None:
    model = torch.nn.Linear(3, 2, bias=True).to(dtype=torch.bfloat16)
    initial = {name: value.detach().float().clone() for name, value in model.named_parameters()}
    ema = ParameterEMA(model, decay=0.9)
    assert all(value.dtype == torch.float32 for value in ema.shadow.values())
    assert all(value.device == model.weight.device for value in ema.shadow.values())
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)
    ema.update(model, step=1)
    for name, parameter in model.named_parameters():
        expected = initial[name] * 0.9 + parameter.detach().float() * 0.1
        torch.testing.assert_close(ema.shadow[name], expected)

    ema.save(tmp_path)
    assert (tmp_path / EMA_STATE_FILENAME).is_file()
    assert json.loads((tmp_path / EMA_METADATA_FILENAME).read_text())["global_step"] == 1

    restored = ParameterEMA(model, decay=0.9)
    restored.load(tmp_path, expected_step=1)
    for name in ema.shadow:
        torch.testing.assert_close(restored.shadow[name], ema.shadow[name], rtol=0.0, atol=0.0)


def test_parameter_ema_rejects_incomplete_v3_shard_manifest(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 2, bias=False)
    ema = ParameterEMA(model, decay=0.9)
    ema.save(tmp_path)
    metadata_path = tmp_path / EMA_METADATA_FILENAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["shards"] = []
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="shard manifest mismatch"):
        ParameterEMA(model, decay=0.9).load(tmp_path)


def test_trainer_updates_ema_once_per_optimizer_step_and_applies_it_to_final_policy(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 2, bias=False)
    args = TrainingArguments(output_dir=str(tmp_path), report_to=[], save_safetensors=True)
    trainer = VLACoTrainer(
        model=model,
        args=args,
        trainer_runtime_config=TrainerRuntimeConfig(parameter_ema_decay=0.5),
    )
    initial = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(2.0)
    trainer.state.global_step = 1
    trainer._maybe_update_parameter_ema()
    expected = initial * 0.5 + model.weight.detach() * 0.5
    torch.testing.assert_close(trainer._parameter_ema.shadow["weight"], expected)
    trainer._maybe_update_parameter_ema()
    torch.testing.assert_close(trainer._parameter_ema.shadow["weight"], expected)

    trainer._save_parameter_ema_checkpoint(trial=None)
    assert (tmp_path / "checkpoint-1" / EMA_STATE_FILENAME).is_file()
    trainer.save_final_policy_model()
    torch.testing.assert_close(model.weight.detach(), expected)
    metadata = json.loads((tmp_path / EMA_METADATA_FILENAME).read_text())
    assert metadata["global_step"] == 1
    assert metadata["applied_to_final_policy"] is True


def test_parameter_ema_shards_round_trip_and_finalize_across_processes(tmp_path: Path) -> None:
    world_size = 2
    checkpoint_dir = tmp_path / "checkpoint-1"
    mp.spawn(
        _distributed_ema_worker,
        args=(world_size, str(tmp_path / "dist_init"), str(checkpoint_dir)),
        nprocs=world_size,
        join=True,
    )

    metadata = json.loads((checkpoint_dir / EMA_METADATA_FILENAME).read_text())
    assert metadata["version"] == 3
    assert metadata["world_size"] == world_size
    assert metadata["global_step"] == 1
    assert metadata["state_sidecars_present"] is True
    assert sum(shard["parameter_count"] for shard in metadata["shards"]) == 3
    assert sum(shard["numel"] for shard in metadata["shards"]) == 43
    for rank in range(world_size):
        filename = EMA_SHARD_FILENAME_TEMPLATE.format(rank=rank, world_size=world_size)
        assert (checkpoint_dir / filename).is_file()


def test_parameter_ema_tracks_fsdp_orig_parameter_local_shards(tmp_path: Path) -> None:
    world_size = 2
    checkpoint_dir = tmp_path / "checkpoint-1"
    mp.spawn(
        _fsdp_local_ema_worker,
        args=(world_size, str(tmp_path / "fsdp_dist_init"), str(checkpoint_dir)),
        nprocs=world_size,
        join=True,
    )

    metadata = json.loads((checkpoint_dir / EMA_METADATA_FILENAME).read_text())
    assert metadata["version"] == 3
    assert metadata["partition_algorithm"] == EMA_FSDP_PARTITION_ALGORITHM
    assert metadata["storage_layout"] == "fsdp_local_shard"
    assert [shard["parameter_count"] for shard in metadata["shards"]] == [1, 2]
    assert [shard["numel"] for shard in metadata["shards"]] == [2, 6]
    assert metadata["total_numel"] == 8
