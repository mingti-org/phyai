"""Tokenized requests and results for Xiaomi Robotics U1 ScanAR inference."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import torch


@dataclass(frozen=True)
class U1GenerationRequest:
    """One unpadded prompt and its optional classifier-free guidance branch.

    `image_size` fixes the height and width in visual tokens. With no size,
    the model generates the header for each image. As in the reference,
    `max_new_tokens` is checked between text tokens and complete image blocks.
    """

    input_ids: torch.Tensor
    unconditional_ids: torch.Tensor | None = None
    unconditional_position_ids: torch.Tensor | None = None
    image_size: tuple[int, int] | None = None
    max_images: int | None = None
    max_new_tokens: int = 32768
    guidance_scale: float = 3.0
    text_temperature: float = 0.7
    text_top_k: int = 5120
    text_top_p: float = 1.0
    visual_temperature: float = 0.7
    visual_top_k: int = 5120
    visual_top_p: float = 1.0
    header: Literal["sample", "greedy"] = "sample"
    seed: int | None = None

    def __post_init__(self) -> None:
        for ids in (self.input_ids, self.unconditional_ids):
            if ids is not None and (
                ids.ndim != 1 or ids.numel() == 0 or ids.dtype != torch.long
            ):
                raise ValueError(
                    "Prompt IDs must be nonempty one-dimensional int64 tensors."
                )
        if self.input_ids is None:
            raise ValueError("Conditional input IDs are required.")
        pos = self.unconditional_position_ids
        if pos is not None and (
            self.unconditional_ids is None
            or pos.shape != self.unconditional_ids.shape
            or pos.dtype != torch.long
        ):
            raise ValueError("Unconditional positions must match their prompt IDs.")
        if self.image_size is not None and (
            len(self.image_size) != 2
            or any(type(n) is not int or n < 1 for n in self.image_size)
        ):
            raise ValueError(
                "image_size must contain a positive integer height and width."
            )
        if self.max_new_tokens < 1 or (
            self.max_images is not None and self.max_images < 0
        ):
            raise ValueError(
                "max_new_tokens must be positive and max_images must be nonnegative."
            )
        if self.header not in ("sample", "greedy"):
            raise ValueError("header must be 'sample' or 'greedy'.")
        if not (0 <= self.text_top_p <= 1 and 0 <= self.visual_top_p <= 1):
            raise ValueError("Top-p thresholds must be between zero and one.")
        if not all(
            isfinite(v)
            for v in (
                self.text_temperature,
                self.visual_temperature,
                self.guidance_scale,
            )
        ):
            raise ValueError("Temperatures and guidance_scale must be finite.")


@dataclass(frozen=True)
class U1GenerationResult:
    """Generated-only CPU token IDs, including image headers and row delimiters."""

    generated_ids: torch.Tensor
    stop_reason: Literal["eos", "length", "max_images"]
