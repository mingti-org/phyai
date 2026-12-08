"""Checkpoint I/O helpers shared by layerwise video/action models."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch


_HF_BOOKKEEPING_KEYS = {"model_type", "_name_or_path", "architectures", "transformers_version"}


def config_kwargs_from_json(checkpoint_dir: str | Path) -> dict[str, Any]:
    config_file = Path(checkpoint_dir).expanduser() / "config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"config.json not found in {config_file.parent}")
    with config_file.open("r", encoding="utf-8") as f:
        config_data = json.load(f)
    return {k: v for k, v in config_data.items() if k not in _HF_BOOKKEEPING_KEYS}


def load_safetensors_state_dict(checkpoint_dir: str | Path) -> dict[str, torch.Tensor]:
    try:
        from safetensors.torch import load_file
    except ImportError as e:
        raise ImportError("safetensors is required to load layerwise video/action checkpoints") from e

    ckpt_dir = Path(checkpoint_dir).expanduser()
    index_file = ckpt_dir / "model.safetensors.index.json"
    single_file = ckpt_dir / "model.safetensors"

    if index_file.exists():
        with index_file.open("r", encoding="utf-8") as f:
            index = json.load(f)
        state_dict: dict[str, torch.Tensor] = {}
        for shard in sorted(set(index["weight_map"].values())):
            state_dict.update(load_file(ckpt_dir / shard))
        return state_dict

    if single_file.exists():
        return load_file(single_file)

    raise FileNotFoundError(
        f"No safetensors checkpoint found in {ckpt_dir}. "
        "Expected model.safetensors or model.safetensors.index.json."
    )


def log_load_result(model_name: str, missing: list[str], unexpected: list[str]) -> None:
    logger = logging.getLogger(__name__)
    if missing:
        logger.warning("%s: %d missing keys (first 5: %s)", model_name, len(missing), missing[:5])
    if unexpected:
        logger.warning("%s: %d unexpected keys (first 5: %s)", model_name, len(unexpected), unexpected[:5])


__all__ = ["config_kwargs_from_json", "load_safetensors_state_dict", "log_load_result"]
