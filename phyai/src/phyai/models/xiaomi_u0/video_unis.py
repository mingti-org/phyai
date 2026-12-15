"""Autoregressive token grammar and sampling for U0 embodied video."""

from collections.abc import Callable
import re

import torch

from phyai.models.xiaomi_u0.logits_processor_unis import BOI, BOV, EOI, EOL, EOS, IMG

BSS = 151746
ESS = 151747
_VISUAL_END = BOV + 131072
_IMAGE_TOP_K = 5120
_MAX_FRAMES = 32
_MAX_FRAME_CODES = 32768
_MAX_HEADER_TOKENS = 32


class VideoSequence:
    """Validate the generated span and keep its completed frame grids in order."""

    def __init__(self, decode_header: Callable[[list[int]], str]) -> None:
        self.decode_header = decode_header
        self.frames: list[torch.Tensor] = []
        self.state = "outside"
        self.header: list[int] = []
        self.codes: list[int] = []
        self.height = self.width = self.column = 0
        self.finished = False

    def sample(
        self, conditional: torch.Tensor, unconditional: torch.Tensor
    ) -> torch.Tensor:
        """Sample visual codes with frame-decayed CFG and choose controls greedily."""
        if self.state != "image" or self.column == self.width:
            return conditional[:, :BOV].argmax(dim=-1, keepdim=True)

        # The released Sequence schedule decays from 3 to 1 over 15 frames.
        scale = 3.0 - 2.0 * min(len(self.frames), 14) / 14
        cond = conditional[:, BOV:_VISUAL_END]
        unc = unconditional[:, BOV:_VISUAL_END]
        scores = unc + scale * (cond - unc)
        cutoff = scores.topk(_IMAGE_TOP_K, dim=-1).values[:, -1:]
        scores = scores.masked_fill(scores < cutoff, -torch.inf)
        if torch.isnan(scores).any().item() or not torch.isfinite(scores).any().item():
            raise RuntimeError("The U0 video sampler produced invalid visual scores.")
        return torch.multinomial(scores.softmax(dim=-1), num_samples=1) + BOV

    def consume(self, token: int) -> bool:
        """Advance one token and indicate whether to append it to the CFG cache."""
        if self.state == "outside":
            if token == BOI:
                if len(self.frames) >= _MAX_FRAMES:
                    raise ValueError("U0 video exceeded the maximum number of frames.")
                self.header = []
                self.state = "header"
                return True
            if token == ESS:
                self.state = "need_eos"
            elif token in (BSS, EOS, IMG, EOI, EOL):
                raise ValueError(
                    f"Unexpected U0 video control token {token} between frames."
                )
            return False

        if self.state == "need_eos":
            if token != EOS:
                raise ValueError(f"Expected U0 video EOS after ESS, got token {token}.")
            self.finished = True
            return False

        if self.state == "header":
            if token == IMG:
                shape = self.decode_header(self.header)
                if re.fullmatch(r"[0-9]+\*[0-9]+", shape) is None:
                    raise ValueError(f"Invalid U0 video frame dimensions {shape!r}.")
                self.height, self.width = map(int, shape.split("*"))
                if not 0 < self.height * self.width <= _MAX_FRAME_CODES:
                    raise ValueError(
                        f"Unsupported U0 video frame dimensions {shape!r}."
                    )
                self.column = 0
                self.codes = []
                self.state = "image"
            else:
                if (
                    token in (BSS, ESS, EOS, BOI, EOI, EOL)
                    or len(self.header) >= _MAX_HEADER_TOKENS
                ):
                    raise ValueError(f"Invalid U0 video frame header token {token}.")
                self.header.append(token)
            return True

        if self.column < self.width:
            if not BOV <= token < _VISUAL_END:
                raise ValueError(f"Invalid U0 visual code token {token}.")
            self.codes.append(token - BOV)
            self.column += 1
        else:
            expected = EOI if len(self.codes) == self.height * self.width else EOL
            if token != expected:
                raise ValueError(
                    f"Expected U0 frame delimiter {expected}, got token {token}."
                )
            if token == EOI:
                self.frames.append(
                    torch.tensor(self.codes, dtype=torch.int64).reshape(
                        self.height, self.width
                    )
                )
                self.state = "outside"
            else:
                self.column = 0
        return True
