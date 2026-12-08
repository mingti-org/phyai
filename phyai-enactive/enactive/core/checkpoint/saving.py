"""Portable safetensors staging and atomic publication for checkpoints."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any

import torch

from enactive.core.checkpoint.schema import validate_policy_safetensors_layout

_SAFE_WEIGHTS_INDEX_FILENAME = "model.safetensors.index.json"


def publish_pretrained_staging(staging: Path, output_dir: Path) -> None:
    """Publish a validated save_pretrained directory without touching resume state."""

    if not validate_policy_safetensors_layout(staging):
        raise ValueError(f"Portable checkpoint staging is missing safetensors weights at {staging}")
    artifacts = sorted(staging.iterdir(), key=lambda path: path.name == _SAFE_WEIGHTS_INDEX_FILENAME)
    unsupported = [path.name for path in artifacts if not path.is_file()]
    if unsupported:
        raise ValueError(f"Portable checkpoint staging contains non-file artifacts: {unsupported}")

    output_dir.mkdir(parents=True, exist_ok=True)
    staged_names = {path.name for path in artifacts}
    stale_weights = {
        path for path in output_dir.glob("model*.safetensors") if path.is_file() and path.name not in staged_names
    }
    stale_index = output_dir / _SAFE_WEIGHTS_INDEX_FILENAME
    if stale_index.is_file() and stale_index.name not in staged_names:
        stale_weights.add(stale_index)
    for path in sorted(stale_weights):
        path.unlink()
    for source in artifacts:
        os.replace(source, output_dir / source.name)


def save_pretrained_safetensors(
    model: Any,
    state_dict: dict[str, torch.Tensor],
    output_dir: Path,
    *,
    max_shard_size: str,
    parameter_dtype: torch.dtype | None = None,
) -> None:
    """Stage and atomically publish portable weights beside distributed state."""

    staging = output_dir.parent / f".{output_dir.name}.safetensors-{os.getpid()}"
    if staging.exists() or staging.is_symlink():
        raise FileExistsError(f"Portable checkpoint staging already exists: {staging}")
    config = getattr(model, "config", None)
    original_config_dtype = getattr(config, "dtype", None) if config is not None else None
    try:
        try:
            model.save_pretrained(
                staging,
                state_dict=state_dict,
                safe_serialization=True,
                max_shard_size=max_shard_size,
            )
        finally:
            if config is not None:
                config.dtype = original_config_dtype
        if parameter_dtype is not None:
            config_path = staging / "config.json"
            config_payload = json.loads(config_path.read_text(encoding="utf-8"))
            config_payload["dtype"] = str(parameter_dtype).removeprefix("torch.")
            config_path.write_text(
                json.dumps(config_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        publish_pretrained_staging(staging, output_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
