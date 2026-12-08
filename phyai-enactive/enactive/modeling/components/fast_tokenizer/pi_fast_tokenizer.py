"""Physical Intelligence FAST action tokenizer (DCT + BPE).

Adapted from ``physical-intelligence/fast`` — ``UniversalActionProcessor``
(``processing_action_tokenizer.py`` in the upstream OpenPI/FAST codebase).

Pipeline
--------
encode:
    actions [T, D]  →  DCT-II (all T coeffs, ortho)  →  round(× scale)
    →  chr(int − min_token)  →  BPE tokenize  →  variable-length token IDs

decode:
    BPE decode  →  ord(char) + min_token  →  reshape [T, D]
    →  IDCT (÷ scale, ortho)  →  actions [T, D]

By default Enactive uses the task-specific VLN h16 BPE assets in
``bpe_assets_vln_h16_v1/``. The original Physical Intelligence BPE assets are
kept in ``bpe_assets_pi_native/`` for controlled ablations.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from scipy.fft import dct, idct
from transformers import PreTrainedTokenizerFast

from torch import Tensor

from enactive.core.checkpoint.action_tokenizer_assets import (
    BPE_ASSET_DIRECTORIES,
    DEFAULT_BPE_ASSET,
    bpe_asset_from_directory,
)
from enactive.modeling.components.fast_tokenizer.base import ActionTokenizerBase

_DEFAULT_BPE_DIR = str(Path(__file__).parent / BPE_ASSET_DIRECTORIES[DEFAULT_BPE_ASSET])


class PIFastTokenizer(ActionTokenizerBase):
    """DCT + BPE action tokenizer (Physical Intelligence FAST)."""

    def __init__(
        self,
        bpe_dir: str | None = None,
        scale: float = 10.0,
        min_token: int = -354,
        vocab_size: int = 2048,
        action_dim: int = 4,
        K_hist: int = 8,
        H_fut: int = 32,
        with_summary: bool = False,
        clip_input: bool = True,
    ) -> None:
        if not isinstance(clip_input, bool):
            raise ValueError("clip_input must be a boolean")
        self.scale = scale
        self.min_token = min_token
        self.vocab_size = vocab_size
        self.action_dim = action_dim
        self.K_hist = K_hist
        self.H_fut = H_fut
        self.with_summary = with_summary
        self.clip_input = clip_input

        bpe_dir = bpe_dir or _DEFAULT_BPE_DIR
        self._bpe_dir = bpe_dir
        self._bpe_tokenizer = PreTrainedTokenizerFast.from_pretrained(
            bpe_dir, clean_up_tokenization_spaces=False
        )

        self._token_names: List[str] = [
            f"<nav_bpe_{i}>" for i in range(vocab_size)
        ] + list(self.delimiter_names.values())

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def num_vocab_tokens(self) -> int:
        return self.vocab_size

    @property
    def special_token_names(self) -> List[str]:
        return self._token_names

    def tokenizer_type(self) -> str:
        return "pi_fast"

    # ------------------------------------------------------------------
    # Encode / decode
    # ------------------------------------------------------------------

    def _encode(self, actions_norm: Tensor) -> List[int]:
        """Encode normalised actions via DCT + BPE.

        Args:
            actions_norm: ``[T, D]`` float tensor.

        Returns:
            Variable-length list of BPE token IDs in ``[0, vocab_size)``.
        """
        arr = actions_norm.detach().float().cpu().numpy()[:, : self.action_dim]  # [T, D]
        if self.clip_input:
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
            arr = np.clip(arr, -1.0, 1.0)
        elif not np.isfinite(arr).all():
            raise ValueError("FAST action encoding requires finite normalized actions")
        dct_coeff = dct(arr, axis=0, norm="ortho")
        dct_coeff = np.around(dct_coeff * self.scale)
        # Convert integers to a character string and BPE-tokenise
        ints = dct_coeff.flatten().astype(int) - self.min_token
        ints = np.maximum(ints, 0)
        # Skip Unicode surrogate range (U+D800–U+DFFF) — Rust tokenizer rejects them
        ints = np.where((ints >= 0xD800) & (ints <= 0xDFFF), ints + 0x800, ints)
        token_str = "".join(map(chr, ints))
        return self._bpe_tokenizer(token_str)["input_ids"]

    def encode_hist(self, actions_norm: Tensor) -> List[int]:
        return self._encode(actions_norm)

    def encode_future(self, actions_norm: Tensor) -> List[int]:
        return self._encode(actions_norm)

    def decode(self, codes: List[int], T: int | None = None) -> Tensor:
        """Decode BPE token IDs back to normalised actions.

        Args:
            codes: list of BPE token IDs.
            T: time horizon (required).

        Returns:
            ``[T, action_dim]`` float tensor.
        """
        import torch

        if T is None:
            T = self.H_fut
        decoded_str = self._bpe_tokenizer.decode(codes)
        dct_coeff = np.array(list(map(ord, decoded_str))) + self.min_token
        expected_len = T * self.action_dim
        if len(dct_coeff) < expected_len:
            dct_coeff = np.pad(dct_coeff, (0, expected_len - len(dct_coeff)))
        elif len(dct_coeff) > expected_len:
            dct_coeff = dct_coeff[:expected_len]
        dct_coeff = dct_coeff.reshape(T, self.action_dim)
        actions = idct(dct_coeff / self.scale, axis=0, norm="ortho")
        return torch.tensor(actions, dtype=torch.float32)

    def decode_strict(self, codes: List[int], T: int) -> Tensor:
        """Require exactly one chunk of DCT coefficients before decoding."""
        codes = self._validate_codes(codes)
        decoded_str = self._bpe_tokenizer.decode(codes)
        expected_len = T * self.action_dim
        if len(decoded_str) != expected_len:
            raise ValueError(
                f"FAST action sequence has {len(decoded_str)} DCT coefficients; expected {expected_len}"
            )
        return super().decode_strict(codes, T)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _get_config_dict(self) -> dict:
        return {
            "type": "pi_fast",
            "bpe_asset": bpe_asset_from_directory(self._bpe_dir),
            "scale": self.scale,
            "min_token": self.min_token,
            "vocab_size": self.vocab_size,
            "action_dim": self.action_dim,
            "K_hist": self.K_hist,
            "H_fut": self.H_fut,
            "with_summary": self.with_summary,
            "clip_input": self.clip_input,
        }
