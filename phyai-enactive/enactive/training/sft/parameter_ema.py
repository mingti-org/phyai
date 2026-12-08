"""Recoverable device-sharded parameter EMA for policy training."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.distributed as dist


EMA_STATE_FILENAME = "parameter_ema.safetensors"
EMA_SHARD_FILENAME_TEMPLATE = "parameter_ema-rank{rank:05d}-of-{world_size:05d}.safetensors"
EMA_METADATA_FILENAME = "parameter_ema.json"
EMA_SCHEMA = "parameter_ema"
EMA_VERSION = 3
EMA_PARTITION_ALGORITHM = "greedy_numel_v1"
EMA_FSDP_PARTITION_ALGORITHM = "fsdp_orig_param_local_shard_v1"


def _named_floating_parameters(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    return {
        name: parameter
        for name, parameter in model.named_parameters()
        if torch.is_floating_point(parameter)
    }


def _partition_parameters(
    parameters: dict[str, torch.nn.Parameter],
    world_size: int,
) -> tuple[dict[str, int], tuple[int, ...]]:
    loads = [0] * world_size
    owners: dict[str, int] = {}
    entries = sorted(
        ((name, int(parameter.numel())) for name, parameter in parameters.items()),
        key=lambda item: (-item[1], item[0]),
    )
    for name, numel in entries:
        owner = min(range(world_size), key=lambda rank: (loads[rank], rank))
        owners[name] = owner
        loads[owner] += numel
    return owners, tuple(loads)


class ParameterEMA:
    """Maintain one deterministic FP32 EMA shard on each model device."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        decay: float,
        rank: int = 0,
        world_size: int = 1,
        fsdp_local_shards: bool = False,
    ) -> None:
        decay = float(decay)
        rank = int(rank)
        world_size = int(world_size)
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"parameter EMA decay must be in [0, 1), got {decay}")
        if world_size < 1:
            raise ValueError(f"parameter EMA world_size must be positive, got {world_size}")
        if not 0 <= rank < world_size:
            raise ValueError(f"parameter EMA rank must be in [0, {world_size}), got {rank}")

        parameters = _named_floating_parameters(model)
        if not parameters:
            raise ValueError("parameter EMA requires at least one floating-point parameter")

        self.decay = decay
        self.rank = rank
        self.world_size = world_size
        self.fsdp_local_shards = bool(fsdp_local_shards)
        self.step = 0
        self._parameter_specs = {
            name: (tuple(parameter.shape), str(parameter.dtype))
            for name, parameter in parameters.items()
        }
        if self.fsdp_local_shards:
            self._validate_process_group()
            self._owners: dict[str, int] = {}
            self.shadow = {
                name: parameter.detach().to(dtype=torch.float32, copy=True)
                for name, parameter in parameters.items()
                if parameter.numel() > 0
            }
            local_layout = torch.tensor(
                [len(self.shadow), sum(value.numel() for value in self.shadow.values())],
                dtype=torch.int64,
                device=next(iter(parameters.values())).device,
            )
            gathered_layout = [torch.zeros_like(local_layout) for _ in range(world_size)]
            dist.all_gather(gathered_layout, local_layout)
            self.shard_parameter_count_by_rank = tuple(int(value[0].item()) for value in gathered_layout)
            self.shard_numel_by_rank = tuple(int(value[1].item()) for value in gathered_layout)
        else:
            self._owners, self.shard_numel_by_rank = _partition_parameters(parameters, world_size)
            self.shadow = {
                name: parameter.detach().to(dtype=torch.float32, copy=True)
                for name, parameter in parameters.items()
                if self._owners[name] == rank
            }
            shard_parameter_counts = [0] * world_size
            for owner in self._owners.values():
                shard_parameter_counts[owner] += 1
            self.shard_parameter_count_by_rank = tuple(shard_parameter_counts)

    def _validate_process_group(self) -> None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("FSDP-local parameter EMA requires an initialized process group")
        if dist.get_world_size() != self.world_size or dist.get_rank() != self.rank:
            raise RuntimeError(
                "parameter EMA process group mismatch: "
                f"expected rank/world={self.rank}/{self.world_size}, "
                f"got {dist.get_rank()}/{dist.get_world_size()}"
            )

    @property
    def owned_parameter_names(self) -> tuple[str, ...]:
        return tuple(self.shadow)

    @property
    def shard_filename(self) -> str:
        if self.world_size == 1:
            return EMA_STATE_FILENAME
        return EMA_SHARD_FILENAME_TEMPLATE.format(rank=self.rank, world_size=self.world_size)

    def _validate_model(self, model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
        parameters = _named_floating_parameters(model)
        specs = {
            name: (tuple(parameter.shape), str(parameter.dtype))
            for name, parameter in parameters.items()
        }
        if specs != self._parameter_specs:
            expected_names = set(self._parameter_specs)
            actual_names = set(specs)
            missing = sorted(expected_names - actual_names)
            extra = sorted(actual_names - expected_names)
            changed = sorted(
                name
                for name in expected_names & actual_names
                if self._parameter_specs[name] != specs[name]
            )
            raise ValueError(
                "parameter EMA model structure changed: "
                f"missing={missing[:5]}, extra={extra[:5]}, changed={changed[:5]}"
            )
        return parameters

    @torch.no_grad()
    def update(self, model: torch.nn.Module, *, step: int) -> None:
        parameters = self._validate_model(model)
        one_minus_decay = 1.0 - self.decay
        for name, shadow in self.shadow.items():
            shadow.mul_(self.decay).add_(parameters[name].detach(), alpha=one_minus_decay)
        self.step = int(step)

    def metadata(self, **extra: Any) -> dict[str, Any]:
        shards = [
            {
                "rank": rank,
                "filename": (
                    EMA_STATE_FILENAME
                    if self.world_size == 1
                    else EMA_SHARD_FILENAME_TEMPLATE.format(rank=rank, world_size=self.world_size)
                ),
                "parameter_count": self.shard_parameter_count_by_rank[rank],
                "numel": self.shard_numel_by_rank[rank],
            }
            for rank in range(self.world_size)
        ]
        return {
            "schema": EMA_SCHEMA,
            "version": EMA_VERSION,
            "decay": self.decay,
            "global_step": self.step,
            "storage_dtype": "float32",
            "accumulator_dtype": "float32",
            "accumulator_device": "model_device",
            "partition_algorithm": (
                EMA_FSDP_PARTITION_ALGORITHM if self.fsdp_local_shards else EMA_PARTITION_ALGORITHM
            ),
            "storage_layout": "fsdp_local_shard" if self.fsdp_local_shards else "whole_parameter_owner",
            "world_size": self.world_size,
            "parameter_count": len(self._parameter_specs),
            "total_numel": sum(self.shard_numel_by_rank),
            "shards": shards,
            **extra,
        }

    def save_shard(self, directory: str | Path) -> Path:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        state_path = root / self.shard_filename
        temporary_state = state_path.with_name(f".{state_path.name}.{os.getpid()}.tmp")
        state = {
            name: value.detach().to(device="cpu", dtype=torch.float32).contiguous()
            for name, value in self.shadow.items()
        }
        try:
            save_file(
                state,
                temporary_state,
                metadata={
                    "schema": EMA_SCHEMA,
                    "version": str(EMA_VERSION),
                    "rank": str(self.rank),
                    "world_size": str(self.world_size),
                },
            )
            os.replace(temporary_state, state_path)
        finally:
            temporary_state.unlink(missing_ok=True)
        return state_path

    def save_metadata(self, directory: str | Path, **extra: Any) -> Path:
        if self.rank != 0:
            raise RuntimeError("only rank 0 may write parameter EMA metadata")
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        metadata_path = root / EMA_METADATA_FILENAME
        temporary_metadata = metadata_path.with_name(f".{metadata_path.name}.{os.getpid()}.tmp")
        try:
            temporary_metadata.write_text(
                json.dumps(self.metadata(**extra), indent=2, ensure_ascii=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary_metadata, metadata_path)
        finally:
            temporary_metadata.unlink(missing_ok=True)
        return metadata_path

    def save(self, directory: str | Path) -> None:
        if self.world_size != 1:
            raise RuntimeError("distributed parameter EMA must save one shard per rank before rank 0 writes metadata")
        self.save_shard(directory)
        self.save_metadata(directory, state_sidecars_present=True)

    def load(self, directory: str | Path, *, expected_step: int | None = None) -> None:
        root = Path(directory)
        metadata = json.loads((root / EMA_METADATA_FILENAME).read_text(encoding="utf-8"))
        if metadata.get("schema") != EMA_SCHEMA or int(metadata.get("version", -1)) not in (1, 2, EMA_VERSION):
            raise ValueError(f"Unsupported parameter EMA metadata: {metadata}")
        if float(metadata.get("decay")) != self.decay:
            raise ValueError(
                f"parameter EMA decay mismatch: checkpoint={metadata.get('decay')} runtime={self.decay}"
            )
        step = int(metadata.get("global_step"))
        if expected_step is not None and step != int(expected_step):
            raise ValueError(f"parameter EMA step mismatch: checkpoint={step} expected={expected_step}")

        version = int(metadata.get("version"))
        if version >= 2:
            checkpoint_world_size = int(metadata.get("world_size", -1))
            if checkpoint_world_size != self.world_size:
                raise ValueError(
                    "parameter EMA world_size mismatch: "
                    f"checkpoint={checkpoint_world_size} runtime={self.world_size}"
                )
            expected_partition = (
                EMA_FSDP_PARTITION_ALGORITHM if self.fsdp_local_shards else EMA_PARTITION_ALGORITHM
            )
            if metadata.get("partition_algorithm") != expected_partition:
                raise ValueError(f"Unsupported parameter EMA partition: {metadata.get('partition_algorithm')}")
            checkpoint_shards = metadata.get("shards", [])
            if version >= 3:
                if not isinstance(checkpoint_shards, list) or len(checkpoint_shards) != self.world_size:
                    raise ValueError(
                        "parameter EMA shard manifest mismatch: "
                        f"expected={self.world_size}, found={len(checkpoint_shards) if isinstance(checkpoint_shards, list) else 'invalid'}"
                    )
                local_shard = checkpoint_shards[self.rank]
                expected_filename = self.shard_filename
                if (
                    not isinstance(local_shard, dict)
                    or int(local_shard.get("rank", -1)) != self.rank
                    or local_shard.get("filename") != expected_filename
                ):
                    raise ValueError(
                        "parameter EMA local shard identity mismatch: "
                        f"checkpoint={local_shard}, expected_rank={self.rank}, "
                        f"expected_filename={expected_filename}"
                    )
                if int(local_shard.get("parameter_count", -1)) != len(self.shadow) or int(
                    local_shard.get("numel", -1)
                ) != sum(value.numel() for value in self.shadow.values()):
                    raise ValueError(
                        "parameter EMA local shard layout mismatch: "
                        f"checkpoint={local_shard}, runtime_count={len(self.shadow)}, "
                        f"runtime_numel={sum(value.numel() for value in self.shadow.values())}"
                    )
            state_path = root / self.shard_filename
            expected_file_names = set(self.shadow)
        else:
            if self.fsdp_local_shards:
                raise ValueError("legacy unsharded parameter EMA cannot load into FSDP-local shards")
            state_path = root / EMA_STATE_FILENAME
            expected_file_names = set(self._parameter_specs)

        loaded_names: set[str] = set()
        with safe_open(state_path, framework="pt", device="cpu") as handle:
            file_names = set(handle.keys())
            if file_names != expected_file_names:
                missing = sorted(expected_file_names - file_names)
                extra = sorted(file_names - expected_file_names)
                raise ValueError(f"parameter EMA state mismatch: missing={missing[:5]}, extra={extra[:5]}")
            for name in self.shadow:
                self.shadow[name].copy_(handle.get_tensor(name))
                loaded_names.add(name)
        if loaded_names != set(self.shadow):
            raise ValueError("parameter EMA state did not load every owned parameter")
        self.step = step

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> None:
        parameters = self._validate_model(model)
        if self.fsdp_local_shards:
            self._validate_process_group()
            for name, shadow in self.shadow.items():
                parameters[name].copy_(shadow)
            return
        if self.world_size == 1:
            for name, parameter in parameters.items():
                parameter.copy_(self.shadow[name])
            return

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("distributed parameter EMA finalization requires an initialized process group")
        if dist.get_world_size() != self.world_size or dist.get_rank() != self.rank:
            raise RuntimeError(
                "parameter EMA process group mismatch: "
                f"expected rank/world={self.rank}/{self.world_size}, "
                f"got {dist.get_rank()}/{dist.get_world_size()}"
            )
        for name, parameter in parameters.items():
            owner = self._owners[name]
            if owner == self.rank:
                parameter.copy_(self.shadow[name])
            dist.broadcast(parameter.data, src=owner)


__all__ = [
    "EMA_METADATA_FILENAME",
    "EMA_FSDP_PARTITION_ALGORITHM",
    "EMA_PARTITION_ALGORITHM",
    "EMA_SCHEMA",
    "EMA_SHARD_FILENAME_TEMPLATE",
    "EMA_STATE_FILENAME",
    "EMA_VERSION",
    "ParameterEMA",
]
