"""Abstract base class for action tokenizers (NVIDIA binning / PI FAST).

All tokenizers accept pre-normalized [-1, 1] action tensors and return
integer code indices that map into ``self.special_token_names``.
"""
from __future__ import annotations

import json
import operator
from abc import ABC, abstractmethod
from typing import List

import torch
from torch import Tensor


class ActionTokenizerBase(ABC):
    """Interface shared by NvidiaBinningTokenizer and PIFastTokenizer."""

    # ------------------------------------------------------------------
    # Abstract
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def num_vocab_tokens(self) -> int:
        """Total number of action-specific tokens to add to the LLM vocab."""

    @property
    @abstractmethod
    def special_token_names(self) -> List[str]:
        """Ordered list of token strings, e.g. ['<nav_act_0>', ...]."""

    @abstractmethod
    def encode_hist(self, actions_norm: Tensor) -> List[int]:
        """Encode normalised history actions [K_hist, D] → list of codes."""

    @abstractmethod
    def encode_future(self, actions_norm: Tensor) -> List[int]:
        """Encode normalised future actions [H_fut, D] → list of codes."""

    @abstractmethod
    def decode(self, codes: List[int], T: int | None = None) -> Tensor:
        """Decode action codes to a normalised ``[T, action_dim]`` tensor."""

    @abstractmethod
    def tokenizer_type(self) -> str:
        """Return 'nvidia' or 'pi_fast'."""

    # ------------------------------------------------------------------
    # Concrete helpers
    # ------------------------------------------------------------------

    @property
    def delimiter_names(self) -> dict[str, str]:
        """Ordered delimiters shared by all action codecs."""
        names = {
            "hist_start": "<|traj_history_start|>",
            "hist_end": "<|traj_history_end|>",
            "fut_start": "<|future_traj_start|>",
            "fut_end": "<|future_traj_end|>",
            "hist_placeholder": "<|traj_history|>",
        }
        if self.with_summary:
            names["summary_start"] = "<summary>"
            names["summary_end"] = "</summary>"
        return names

    def token_ids(self, tokenizer, *, code_token_ids=None) -> list[int]:
        """Resolve action code IDs in the text tokenizer, excluding delimiters."""
        if code_token_ids is None:
            names = self.special_token_names[: self.num_vocab_tokens]
            ids = [tokenizer.convert_tokens_to_ids(name) for name in names]
        else:
            ids = list(code_token_ids)
        unknown_id = getattr(tokenizer, "unk_token_id", None)
        if len(ids) != self.num_vocab_tokens or any(
            token_id is None or token_id == unknown_id for token_id in ids
        ):
            raise ValueError("Action vocabulary contains missing tokens; add action tokens to the text tokenizer first")
        try:
            ids = [operator.index(token_id) for token_id in ids]
        except TypeError as exc:
            raise ValueError("Action vocabulary token IDs must be integers") from exc
        if any(token_id < 0 for token_id in ids) or len(set(ids)) != len(ids):
            raise ValueError("Action vocabulary token IDs must be non-negative and unique")
        if code_token_ids is not None and not set(ids).issubset(tokenizer.get_vocab().values()):
            raise ValueError("Explicit action token IDs must belong to the text tokenizer vocabulary")
        return ids

    def _validate_codes(self, codes: List[int]) -> list[int]:
        try:
            codes = [operator.index(code) for code in codes]
        except TypeError as exc:
            raise ValueError("Action codes must be integers") from exc
        if any(code < 0 or code >= self.num_vocab_tokens for code in codes):
            raise ValueError(f"Action codes must be in [0, {self.num_vocab_tokens})")
        return codes

    def codes_to_token_ids(self, codes: List[int], tokenizer, *, code_token_ids=None) -> list[int]:
        """Map codec IDs through the text tokenizer's actual vocabulary."""
        ids = self.token_ids(tokenizer, code_token_ids=code_token_ids)
        return [ids[code] for code in self._validate_codes(codes)]

    def token_ids_to_codes(self, ids: List[int], tokenizer, *, code_token_ids=None) -> list[int]:
        """Reject text/delimiter IDs rather than silently treating them as actions."""
        code_by_id = {
            token_id: code for code, token_id in enumerate(self.token_ids(tokenizer, code_token_ids=code_token_ids))
        }
        try:
            return [code_by_id[operator.index(token_id)] for token_id in ids]
        except (KeyError, TypeError) as exc:
            raise ValueError("Token sequence contains an ID outside the action vocabulary") from exc

    def decode_strict(self, codes: List[int], T: int) -> Tensor:
        """Decode a complete finite action chunk, raising on malformed output."""
        try:
            horizon = operator.index(T)
        except TypeError as exc:
            raise ValueError("Action decode horizon must be a positive integer") from exc
        if horizon <= 0:
            raise ValueError("Action decode horizon must be a positive integer")
        actions = self.decode(self._validate_codes(codes), T=horizon)
        expected_shape = (horizon, self.action_dim)
        if not isinstance(actions, Tensor) or tuple(actions.shape) != expected_shape:
            raise ValueError(f"Decoded actions must have shape {expected_shape}")
        if not bool(torch.isfinite(actions).all()):
            raise ValueError("Decoded actions must be finite")
        return actions

    def add_tokens_to_tokenizer(self, tokenizer) -> int:
        """Add action tokens to a HuggingFace tokenizer if not present.

        Returns:
            Number of newly added tokens (0 if all already present).
        """
        existing = set(tokenizer.get_vocab().keys())
        to_add = [t for t in self.special_token_names if t not in existing]
        if not to_add:
            return 0
        return tokenizer.add_special_tokens({"additional_special_tokens": to_add})

    def save_config(self, path: str) -> None:
        """Write a JSON file that allows ``create_action_tokenizer`` to
        reconstruct this tokenizer at eval time."""
        cfg = self._get_config_dict()
        with open(path, "w") as f:
            json.dump(cfg, f, indent=2)

    @abstractmethod
    def _get_config_dict(self) -> dict:
        """Return a JSON-serialisable dict for ``save_config``."""
