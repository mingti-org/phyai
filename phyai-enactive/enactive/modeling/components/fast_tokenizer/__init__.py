"""Action tokenizer package for full_cot_hist_act mode.

Provides two interchangeable tokenizer backends:

* **nvidia** (default) — Alpamayo-style uniform binning (``NvidiaBinningTokenizer``)
* **pi_fast** — Physical Intelligence DCT + BPE (``PIFastTokenizer``)

Use the factory ``create_action_tokenizer(type, **kwargs)`` to instantiate.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from enactive.core.checkpoint.action_tokenizer_assets import (
    resolve_bpe_asset_directory as _resolve_bpe_asset_directory,
)
from enactive.modeling.components.fast_tokenizer.base import ActionTokenizerBase
from enactive.modeling.components.fast_tokenizer.nvidia_binning_tokenizer import NvidiaBinningTokenizer
from enactive.modeling.components.fast_tokenizer.pi_fast_tokenizer import PIFastTokenizer


_TOKENIZER_PACKAGE_DIR = Path(__file__).parent
SUPPORTED_ACTION_TOKENIZER_TYPES = frozenset({"nvidia", "pi_fast"})


def resolve_bpe_asset_directory(bpe_asset: str) -> str:
    return _resolve_bpe_asset_directory(
        bpe_asset,
        package_dir=_TOKENIZER_PACKAGE_DIR,
    )


def create_action_tokenizer(
    tokenizer_type: str = "nvidia",
    *,
    num_bins: int = 1000,
    action_dim: int = 4,
    K_hist: int = 8,
    H_fut: int = 32,
    bpe_dir: Optional[str] = None,
    scale: float = 10.0,
    min_token: int = -354,
    vocab_size: int = 2048,
    with_summary: bool = False,
    clip_input: bool = True,
) -> ActionTokenizerBase:
    """Factory — build an action tokenizer from config.

    Args:
        tokenizer_type: ``"nvidia"`` or ``"pi_fast"``.
        num_bins: (nvidia) number of uniform bins (default 1000).
        action_dim: action dimensionality (default 4).
        K_hist: history steps (default 8).
        H_fut: future steps (default 32).
        bpe_dir: (pi_fast) path to BPE assets directory.
        scale: (pi_fast) DCT scale factor (default 10).
        min_token: (pi_fast) minimum DCT coefficient offset (default -354).
        vocab_size: (pi_fast) BPE vocabulary size (default 2048).
        clip_input: (pi_fast) clip normalized inputs to [-1, 1] (default True).
        with_summary: add ``<summary>``/``</summary>`` to the special token list
            (enable_summary pipeline). Default False.
    """
    tokenizer_type = str(tokenizer_type).strip().lower().replace("-", "_")
    if tokenizer_type == "nvidia":
        if clip_input is not True:
            raise ValueError("clip_input=False is only supported by pi_fast")
        return NvidiaBinningTokenizer(
            num_bins=num_bins,
            action_dim=action_dim,
            K_hist=K_hist,
            H_fut=H_fut,
            with_summary=with_summary,
        )
    elif tokenizer_type == "pi_fast":
        return PIFastTokenizer(
            bpe_dir=bpe_dir,
            scale=scale,
            min_token=min_token,
            vocab_size=vocab_size,
            action_dim=action_dim,
            K_hist=K_hist,
            H_fut=H_fut,
            with_summary=with_summary,
            clip_input=clip_input,
        )
    else:
        raise ValueError(
            f"Unknown action tokenizer type: {tokenizer_type!r}. "
            f"Expected 'nvidia' or 'pi_fast'."
        )


def load_action_tokenizer(config_path: str) -> ActionTokenizerBase:
    """Reconstruct a tokenizer from a saved ``action_tokenizer_config.json``."""
    with open(config_path) as f:
        cfg = json.load(f)
    tok_type = cfg.pop("type")
    if "bpe_dir" in cfg:
        raise ValueError(
            "Path-based bpe_dir is not accepted in checkpoint artifacts; "
            "migrate the sidecar to a portable bpe_asset ID."
        )
    bpe_asset = cfg.pop("bpe_asset", None)
    if tok_type == "pi_fast":
        if bpe_asset is None:
            raise ValueError("pi_fast checkpoint config requires bpe_asset")
        cfg["bpe_dir"] = resolve_bpe_asset_directory(bpe_asset)
    elif bpe_asset is not None:
        raise ValueError(f"bpe_asset is only valid for pi_fast, got tokenizer type {tok_type!r}")
    allowed = {
        "num_bins",
        "action_dim",
        "K_hist",
        "H_fut",
        "bpe_dir",
        "scale",
        "min_token",
        "vocab_size",
        "with_summary",
        "clip_input",
    }
    cfg = {k: v for k, v in cfg.items() if k in allowed}
    return create_action_tokenizer(tok_type, **cfg)


__all__ = [
    "ActionTokenizerBase",
    "NvidiaBinningTokenizer",
    "PIFastTokenizer",
    "SUPPORTED_ACTION_TOKENIZER_TYPES",
    "create_action_tokenizer",
    "load_action_tokenizer",
    "resolve_bpe_asset_directory",
]
