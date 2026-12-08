"""NVIDIA / Alpamayo-style uniform-binning action tokenizer.

Adapted from Alpamayo ``DeltaTrajectoryTokenizer``
(``delta_tokenizer.py`` in the upstream Alpamayo codebase).

Enactive actions are already normalised to [-1, 1] by the collator, so the
tokenizer simply maps each scalar to one of ``num_bins`` uniform bins::

    encode:  code = round((x + 1) / 2 * (num_bins - 1)),  clamp [0, num_bins-1]
    decode:  x    = code / (num_bins - 1) * 2 - 1

Output tokens per sample (fixed):
    future: H_fut * action_dim   (default 32 * 4 = 128)
    hist  : K_hist * action_dim  (default  8 * 4 =  32)
"""
from __future__ import annotations

from typing import List

import torch
from torch import Tensor

from enactive.modeling.components.fast_tokenizer.base import ActionTokenizerBase


class NvidiaBinningTokenizer(ActionTokenizerBase):
    """Uniform-binning action tokenizer (Alpamayo-style)."""

    def __init__(
        self,
        num_bins: int = 1000,
        action_dim: int = 4,
        K_hist: int = 8,
        H_fut: int = 32,
        with_summary: bool = False,
    ) -> None:
        self.num_bins = num_bins
        self.action_dim = action_dim
        self.K_hist = K_hist
        self.H_fut = H_fut
        self.with_summary = with_summary
        self._token_names: List[str] = [
            f"<nav_act_{i}>" for i in range(num_bins)
        ] + list(self.delimiter_names.values())

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def num_vocab_tokens(self) -> int:
        return self.num_bins

    @property
    def special_token_names(self) -> List[str]:
        return self._token_names

    def tokenizer_type(self) -> str:
        return "nvidia"

    # ------------------------------------------------------------------
    # Encode / decode
    # ------------------------------------------------------------------

    def _encode(self, actions_norm: Tensor) -> List[int]:
        """Quantise a normalised ``[-1, 1]`` action tensor to bin indices.

        Args:
            actions_norm: ``[T, D]`` float tensor in ``[-1, 1]``.

        Returns:
            Flat list of ``T * D`` integer codes in ``[0, num_bins - 1]``.
        """
        x = actions_norm.float()[:, : self.action_dim]
        # [-1, 1] → [0, 1] → [0, num_bins - 1]
        codes = ((x + 1.0) / 2.0 * (self.num_bins - 1)).round().long()
        codes = codes.clamp(0, self.num_bins - 1)
        return codes.reshape(-1).tolist()

    def encode_hist(self, actions_norm: Tensor) -> List[int]:
        return self._encode(actions_norm)

    def encode_future(self, actions_norm: Tensor) -> List[int]:
        return self._encode(actions_norm)

    def decode(self, codes: List[int], T: int | None = None) -> Tensor:
        """Decode bin indices back to normalised ``[-1, 1]`` actions.

        Args:
            codes: flat list of integer bin indices.
            T: number of timesteps (inferred from ``len(codes) / action_dim``
               if *None*).

        Returns:
            ``[T, action_dim]`` float tensor in ``[-1, 1]``.
        """
        t = torch.tensor(codes, dtype=torch.float32)
        x = t / (self.num_bins - 1) * 2.0 - 1.0
        if T is None:
            T = len(codes) // self.action_dim
        return x.reshape(T, self.action_dim)

    def decode_strict(self, codes: List[int], T: int) -> Tensor:
        """Reject incomplete or overlong scalar-bin action chunks."""
        if len(codes) != T * self.action_dim:
            raise ValueError(f"Binned action sequence has {len(codes)} codes; expected {T * self.action_dim}")
        return super().decode_strict(codes, T)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _get_config_dict(self) -> dict:
        return {
            "type": "nvidia",
            "num_bins": self.num_bins,
            "action_dim": self.action_dim,
            "K_hist": self.K_hist,
            "H_fut": self.H_fut,
            "with_summary": self.with_summary,
        }
