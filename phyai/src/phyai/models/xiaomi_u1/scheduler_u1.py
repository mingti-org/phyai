"""Row-parallel generation for the Xiaomi Robotics U1 ScanAR checkpoint."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

from phyai.models.xiaomi_u1.requests_u1 import U1GenerationRequest, U1GenerationResult
from phyai.runtime.schedule import Scheduler

if TYPE_CHECKING:
    from phyai.models.xiaomi_u1.model_runner_u1 import U1ModelRunner


# The U1 BPE splits every digit independently, including multi-digit image sizes.
_HEADER_ALPHABET = "0123456789*"
_HEADER_TOKEN_IDS = (*range(15, 25), 9)


def sample(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Apply U1's top-k and nucleus sampling to each row independently."""
    shape = logits.shape[:-1]
    scores = logits.reshape(-1, logits.shape[-1]).float()
    if temperature <= 0:
        return scores.argmax(-1).view(shape)
    scores = scores / temperature
    if 0 < top_k < scores.shape[-1]:
        values, indices = scores.topk(top_k, dim=-1)
    else:
        values, indices = scores.sort(dim=-1, descending=True)
    if top_p < 1.0:
        probs = values.softmax(-1)
        values = values.masked_fill(probs.cumsum(-1) - probs > top_p, -torch.inf)
    choice = torch.multinomial(values.softmax(-1), 1, generator=generator)
    return indices.gather(-1, choice).view(shape)


class _Generation:
    """Position and output accounting for one conditional/CFG request."""

    def __init__(self, runner: U1ModelRunner, request: U1GenerationRequest) -> None:
        self.runner = runner
        self.request = request
        self.cfg = runner.config
        device = runner.device
        self.generator = torch.Generator(device=device)
        if request.seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(request.seed)
        self.header_tokens = torch.tensor(
            [*_HEADER_TOKEN_IDS, self.cfg.img_token_id], device=device
        )

        inputs = [request.input_ids]
        positions = [torch.arange(request.input_ids.numel(), device=device)]
        starts = [request.input_ids.numel()]
        if request.guidance_scale != 1.0 and request.unconditional_ids is not None:
            ids = request.unconditional_ids
            inputs.append(ids)
            if request.unconditional_position_ids is None:
                positions.append(torch.arange(ids.numel(), device=device))
                starts.append(ids.numel())
            else:
                positions.append(request.unconditional_position_ids.to(device))
                # Instruction-free CFG preserves conditional RoPE positions across gaps.
                starts.append(starts[0])
        for ids in inputs:
            if ids.numel() > runner.capacity:
                raise ValueError("Prompt exceeds the configured U1 cache capacity.")
            if (ids < 0).any().item() or (ids >= self.cfg.vocab_size).any().item():
                raise ValueError("Prompt contains an out-of-vocabulary token.")
        self.last = runner.prefill([ids.to(device) for ids in inputs], positions)
        self.next_pos = torch.tensor(starts, device=device)[:, None]
        self.output = torch.empty(
            runner.capacity - runner.length, device=device, dtype=torch.long
        )
        self.count = 0

    def positions(self, count: int) -> torch.Tensor:
        return self.next_pos + torch.arange(count, device=self.runner.device)

    def feed(
        self, tokens: torch.Tensor, mode: Literal["causal", "row"] = "causal"
    ) -> torch.Tensor:
        ids = tokens.reshape(1, -1).expand(self.next_pos.shape[0], -1)
        count = ids.shape[1]
        hidden = self.runner.forward(ids, self.positions(count), mode=mode)
        self.output[self.count : self.count + count] = ids[0]
        self.next_pos += count
        self.count += count
        self.last = hidden[:, -1]
        return hidden

    def tokens(self, *values: int) -> torch.Tensor:
        return torch.tensor(values, device=self.runner.device, dtype=torch.long)

    def image_header(self) -> tuple[int, int]:
        size = self.request.image_size
        if size is not None:
            h, w = size
            token_ids = [
                _HEADER_TOKEN_IDS[_HEADER_ALPHABET.index(c)] for c in f"{h}*{w}"
            ]
            self.feed(
                self.tokens(self.cfg.boi_token_id, *token_ids, self.cfg.img_token_id)
            )
            return h, w

        self.feed(self.tokens(self.cfg.boi_token_id))
        text = ""
        temperature = (
            self.request.text_temperature if self.request.header == "sample" else 0.0
        )
        while len(text) <= 8:
            logits = self.runner.project_text(self.last[0])[self.header_tokens]
            index = sample(logits, temperature, 0, 1.0, self.generator)
            self.feed(self.header_tokens[index])
            index = int(index)
            if index == len(_HEADER_ALPHABET):
                height, _, width = text.partition("*")
                if (
                    height.isdecimal()
                    and width.isdecimal()
                    and min(int(height), int(width)) > 0
                ):
                    return int(height), int(width)
                break
            text += _HEADER_ALPHABET[index]
        raise ValueError(f"U1 generated an invalid image header {text!r}.")

    def visual_tokens(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.runner.project_visual(hidden)
        scores = logits[0]
        if logits.shape[0] == 2:
            scores = logits[1] + self.request.guidance_scale * (scores - logits[1])
        return self.cfg.visual_token_offset + sample(
            scores,
            self.request.visual_temperature,
            self.request.visual_top_k,
            self.request.visual_top_p,
            self.generator,
        )

    def generate_image(self) -> None:
        height, width = self.image_header()
        prefix = self.runner.length
        if prefix + height * (width + 1) > self.runner.capacity:
            raise ValueError(
                f"Image grid {height}x{width} exceeds the remaining U1 cache capacity."
            )

        first_positions = self.positions(width)
        first_start = self.count
        for column in range(width):
            token = self.visual_tokens(self.last).view(1)
            if column == width - 1:
                control = (
                    self.cfg.eoi_token_id if height == 1 else self.cfg.eol_token_id
                )
                token = torch.cat((token, self.tokens(control)))
            self.feed(token)
        if height == 1:
            return

        # Re-read the first row over the prefix alone at its original RoPE positions.
        # Only these hidden states predict row 1. Later rows retain the original causal KV.
        first_ids = self.output[first_start : first_start + width].expand(
            self.next_pos.shape[0], -1
        )
        previous = self.runner.forward(
            first_ids, first_positions, mode="commit", context_len=prefix
        )
        for row_index in range(1, height):
            row = self.visual_tokens(previous)
            control = (
                self.cfg.eoi_token_id
                if row_index == height - 1
                else self.cfg.eol_token_id
            )
            hidden = self.feed(torch.cat((row, self.tokens(control))), mode="row")
            previous = hidden[:, :width]

    def run(self) -> U1GenerationResult:
        request = self.request
        images = 0
        reason: Literal["eos", "length", "max_images"] = "length"
        while (
            self.count < request.max_new_tokens
            and self.runner.length < self.runner.capacity
        ):
            logits = self.runner.project_text(self.last[0])
            token = sample(
                logits,
                request.text_temperature,
                request.text_top_k,
                request.text_top_p,
                self.generator,
            )
            token_id = int(token)
            if token_id == self.cfg.boi_token_id:
                if request.max_images is not None and images >= request.max_images:
                    reason = "max_images"
                    break
                self.generate_image()
                images += 1
            else:
                self.feed(token)
                if token_id == self.cfg.eos_token_id:
                    reason = "eos"
                    break
        return U1GenerationResult(self.output[: self.count].cpu(), reason)


class U1Scheduler(Scheduler):
    def __init__(self, runner: U1ModelRunner) -> None:
        self.runner = runner

    def setup(self) -> None:
        self.runner.setup()

    @torch.inference_mode()
    def step(self, request: U1GenerationRequest) -> U1GenerationResult:
        return _Generation(self.runner, request).run()

    def close(self) -> None:
        self.runner.close()
