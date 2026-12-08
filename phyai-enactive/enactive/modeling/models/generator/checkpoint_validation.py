"""Bounded-memory validation for exported Generator checkpoints."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open


def _checkpoint_weight_map(checkpoint_dir: Path) -> dict[str, str]:
    index_path = checkpoint_dir / "model.safetensors.index.json"
    single_path = checkpoint_dir / "model.safetensors"
    if index_path.is_file() and single_path.is_file():
        raise RuntimeError(
            f"Ambiguous Generator weights: both {index_path.name} and {single_path.name} exist"
        )
    if index_path.is_file():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(f"Invalid safetensors weight map: {index_path}")
        if not all(isinstance(key, str) and isinstance(value, str) for key, value in weight_map.items()):
            raise RuntimeError(f"Invalid safetensors weight-map entry: {index_path}")
        return dict(weight_map)
    if single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as handle:
            return {key: single_path.name for key in handle.keys()}
    raise FileNotFoundError(f"No safetensors weights found in {checkpoint_dir}")


def validate_checkpoint_weights(model: torch.nn.Module, checkpoint_dir: str | Path) -> dict[str, Any]:
    """Compare every serialized tensor with the in-memory source model.

    Only one safetensors shard and one source tensor transfer are live at a
    time, so validating a large checkpoint does not require constructing a
    second model or collecting all shards into a state-dict copy.
    """

    root = Path(checkpoint_dir)
    weight_map = _checkpoint_weight_map(root)
    expected = model.state_dict(keep_vars=True)
    expected_keys = set(expected)
    serialized_keys = set(weight_map)
    missing = sorted(expected_keys - serialized_keys)
    unexpected = sorted(serialized_keys - expected_keys)
    if missing or unexpected:
        raise RuntimeError(
            "Generator checkpoint tensor names do not match the source model: "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}"
        )

    by_shard: dict[str, list[str]] = defaultdict(list)
    for key, shard_name in weight_map.items():
        by_shard[shard_name].append(key)

    referenced_shards = set(by_shard)
    artifact_shards = {path.name for path in root.glob("model*.safetensors")}
    stale_shards = sorted(artifact_shards - referenced_shards)
    if stale_shards:
        raise RuntimeError(
            f"Generator checkpoint contains unreferenced weight shards: {stale_shards[:10]}"
        )

    checked = 0
    for shard_name, indexed_keys in sorted(by_shard.items()):
        shard_path = root / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing Generator checkpoint shard: {shard_path}")
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            actual_keys = set(handle.keys())
            declared_keys = set(indexed_keys)
            if actual_keys != declared_keys:
                raise RuntimeError(
                    f"Generator shard/index disagreement for {shard_name}: "
                    f"missing={sorted(declared_keys - actual_keys)[:10]}, "
                    f"unexpected={sorted(actual_keys - declared_keys)[:10]}"
                )
            for key in sorted(indexed_keys):
                saved = handle.get_tensor(key)
                source = expected[key].detach()
                if tuple(saved.shape) != tuple(source.shape):
                    raise RuntimeError(
                        f"Generator tensor shape mismatch for {key}: "
                        f"saved={tuple(saved.shape)}, source={tuple(source.shape)}"
                    )
                if saved.dtype != source.dtype:
                    raise RuntimeError(
                        f"Generator tensor dtype mismatch for {key}: "
                        f"saved={saved.dtype}, source={source.dtype}"
                    )
                source_cpu = source.to(device="cpu")
                if not torch.equal(saved, source_cpu):
                    raise RuntimeError(f"Generator tensor value mismatch for {key}")
                checked += 1

    return {
        "tensor_count": checked,
        "shard_count": len(by_shard),
    }


__all__ = ["validate_checkpoint_weights"]
