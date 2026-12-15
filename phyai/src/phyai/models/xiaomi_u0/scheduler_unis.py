"""Single-sequence U0 generation over independent conditional KV pools."""

from __future__ import annotations

from typing import Any

import torch

from phyai.layers.attention.enums import AttnLayout, AttnMode
from phyai.layers.attention.paged.base import PagedAttnMetadata
from phyai.models.xiaomi_u0.logits_processor_unis import (
    BOI,
    EOI,
    EOS,
    UnbatchedClassifierFreeGuidanceLogitsForVisualTokenWithDifferentialTopKProcessor,
)
from phyai.models.xiaomi_u0.model_runner_unis import UNISForwardBatch, UNISModelRunner
from phyai.models.xiaomi_u0.modeling_unis_ar import UNISForCausalLM
from phyai.models.xiaomi_u0.requests_unis import (
    UNISGenerationRequest,
    UNISGenerationResult,
    UNISVideoRequest,
)
from phyai.models.xiaomi_u0.video_unis import BSS, VideoSequence
from phyai.runtime.schedule import Scheduler
from phyai.utils import get_logger

logger = get_logger(__name__)

_IMAGE_TOKEN_COUNT = 4169
_IMAGE_TRAILER = (EOI, 151747)


def _image_trailer_ready(generated: list[int]) -> bool:
    """Allow EOS only at the final position after a generated EOI and ESS."""
    return (
        len(generated) == _IMAGE_TOKEN_COUNT - 1
        and tuple(generated[-2:]) == _IMAGE_TRAILER
    )


def _image_sampling_scores(
    processed_scores: torch.Tensor, generated: list[int]
) -> torch.Tensor:
    """Constrain fixed-image EOS without changing reference processor scores."""
    scores = processed_scores.clone()
    if not _image_trailer_ready(generated):
        scores[:, EOS] = -torch.inf
    return scores


class _HeaderTokenizer:
    """Encode fixed headers and decode model-selected grid dimensions."""

    def __init__(self, mapping: dict[str, list[int]]) -> None:
        """Validate and copy the released fixed-grid digit and delimiter mappings."""
        expected = {
            **{str(index): [15 + index] for index in range(10)},
            "*": [9],
            "64*64": [21, 19, 9, 21, 19],
        }
        for key, values in expected.items():
            actual = mapping.get(key)
            if (
                not isinstance(actual, list)
                or any(type(value) is not int for value in actual)
                or actual != values
            ):
                raise ValueError(f"Unsupported U0 header mapping for {key!r}.")
        self.mapping = {key: values.copy() for key, values in expected.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Return a copy of a known header encoding without adding special tokens."""
        if add_special_tokens:
            raise ValueError("The U0 header does not add special tokens.")
        return self.mapping[text].copy()

    def decode(self, tokens: list[int] | torch.Tensor) -> str:
        """Decode individual digit and delimiter IDs in a dimension header."""
        values = tokens.tolist() if isinstance(tokens, torch.Tensor) else list(tokens)
        symbols = {ids[0]: text for text, ids in self.mapping.items() if len(ids) == 1}
        if any(token not in symbols for token in values):
            raise ValueError("Invalid U0 dimension header token.")
        return "".join(symbols[token] for token in values)


def _seed_request(device: torch.device, seed: int) -> None:
    """Seed only the generators covered by the request's fork_rng context."""
    if device.type != "cuda" or device.index is None:
        raise ValueError("U0 sampling requires an explicit CUDA device index.")
    torch.random.default_generator.manual_seed(seed)
    torch.cuda.default_generators[device.index].manual_seed(seed)


def _metadata(start: int, end: int, positions: torch.Tensor) -> PagedAttnMetadata:
    """Describe contiguous cache slots with independently supplied RoPE positions."""
    device = positions.device

    def ints(values: list[int]) -> torch.Tensor:
        """Create an int32 metadata tensor on the requested device."""
        return torch.tensor(values, device=device, dtype=torch.int32)

    return PagedAttnMetadata(
        mode=AttnMode.PREFILL if start == 0 else AttnMode.DECODE,
        layout=AttnLayout.RAGGED_3D,
        batch_size=1,
        num_query_tokens=end - start,
        cu_seqlens_q=ints([0, end - start]),
        cu_seqlens_kv=ints([0, end]),
        seq_lens_kv=ints([end]),
        paged_kv_indptr=ints([0, end]),
        paged_kv_indices=torch.arange(end, device=device, dtype=torch.int32),
        paged_kv_last_page_len=ints([1]),
        write_indices=torch.arange(start, end, device=device, dtype=torch.int64),
        position_ids=positions.reshape(-1),
    )


class _Output(dict):
    """Expose branch logits and a cache handle through a dictionary-compatible result."""

    @property
    def logits(self) -> torch.Tensor:
        """Return the logits tensor stored in the branch result."""
        return self["logits"]


class _Branch:
    """Bridge the official processor to a runner-owned cache."""

    def __init__(self, runner: UNISModelRunner) -> None:
        """Associate a runner with an empty token history and no cached logits."""
        self.runner = runner
        self.history: torch.Tensor | None = None
        self.last_logits: torch.Tensor | None = None

    def forward(
        self, ids: torch.Tensor, positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Append query tokens, plan their cache writes and return copied last-token logits."""
        start = 0 if self.history is None else self.history.shape[1]
        self.history = (
            ids.clone() if start == 0 else torch.cat((self.history, ids), dim=1)
        )
        end = self.history.shape[1]
        if positions is None:
            positions = torch.arange(start, end, device=ids.device).unsqueeze(0)
        self.runner.plan_inference(_metadata(start, end, positions))
        last_token_only = start == 0 and (ids == BOI).any().item()
        batch = UNISForwardBatch(ids, positions, last_token_only=last_token_only)
        self.last_logits = self.runner.forward(batch)[:, -1].clone()
        return self.last_logits

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_cache: bool,
        past_key_values: Any,
    ) -> _Output:
        """Serve an unpadded cached model call using this branch as the cache handle."""
        if not use_cache or not torch.all(attention_mask == 1).item():
            raise ValueError("U0 supports unpadded cached unconditional input only.")
        if self.history is None:
            if past_key_values is not None:
                raise ValueError("Unexpected cache handle before the first forward.")
        elif input_ids.shape[1] != 1 or past_key_values is not self:
            raise ValueError(
                "Unconditional decode requires one token and its branch handle."
            )
        logits = self.forward(input_ids)
        if attention_mask.shape[1] != self.history.shape[1]:
            raise ValueError("Unconditional mask length does not match the cache.")
        return _Output(logits=logits.unsqueeze(1), past_key_values=self)


class UNISGenerationScheduler(Scheduler):
    """Own CFG branches, processing, sampling and termination.

    Supports fixed-grid images, multi-view images and interleaved video tokens.
    Visual code decoding is separate.
    """

    def __init__(
        self,
        model: UNISForCausalLM,
        *,
        capacity: int,
        tokenizer_mapping: dict[str, list[int]],
        paged_backend: str = "flashinfer",
    ) -> None:
        """Validate header mappings and create runners for two independent CFG caches."""
        self.model = model
        self.capacity = capacity
        self.tokenizer = _HeaderTokenizer(tokenizer_mapping)
        self.runners = [
            UNISModelRunner(model, capacity=capacity, paged_backend=paged_backend)
            for _ in range(2)
        ]
        self._ready = False

    def setup(self) -> None:
        """Set up both runners, releasing their resources if either setup fails."""
        if self._ready:
            raise RuntimeError("The U0 scheduler is already set up.")
        try:
            for runner in self.runners:
                runner.setup()
        except Exception:
            self.close()
            raise
        self._ready = True

    @torch.inference_mode()
    def step(
        self, request: UNISGenerationRequest | UNISVideoRequest
    ) -> UNISGenerationResult:
        """Reset branch caches and generate the requested token sequence.

        Sampling uses a forked CPU/CUDA RNG state seeded for this request.
        Regression replay substitutes supplied tokens for sampling and marks
        the result accordingly. Returned CPU IDs exclude the prompt; the final
        sampled or replayed token is not fed back for another model forward.
        T2I and X2I require the complete image trailer before EOS. Scene Gen
        and Transfer stop at EOI or EOS. Captured processor scores remain distinct from
        constrained sampling scores.
        """
        if not self._ready:
            raise RuntimeError("Call setup before U0 generation.")
        if not isinstance(request, (UNISGenerationRequest, UNISVideoRequest)):
            raise TypeError("Expected UNISGenerationRequest or UNISVideoRequest.")
        for ids in (request.input_ids, request.unconditional_ids):
            if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 2:
                raise ValueError("U0 expects one nonempty unpadded token sequence.")
            if ids.dtype != torch.int64:
                raise ValueError("Input token IDs must be int64.")
            if (ids < 0).any().item() or (
                ids >= self.model.lm_head.out_features
            ).any().item():
                raise ValueError("Input tokens must be within the U0 vocabulary.")
        if request.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")
        longest = max(request.input_ids.shape[1], request.unconditional_ids.shape[1])
        if longest + request.max_new_tokens > self.capacity:
            raise ValueError("The request exceeds the configured cache capacity.")
        if isinstance(request, UNISVideoRequest):
            return self._generate_video(request)
        if request.scene_gen and request.transfer:
            raise ValueError("Select either Scene Gen or Transfer for one request.")
        replay = request.replay_ids
        if replay is not None:
            if replay.ndim != 1 or replay.dtype != torch.int64:
                raise ValueError(
                    "Regression replay IDs must be a one-dimensional int64 tensor."
                )
            if replay.numel() < request.max_new_tokens:
                raise ValueError(
                    "Replay must provide every requested prediction token."
                )
            if (replay < 0).any().item() or (
                replay >= self.model.lm_head.out_features
            ).any().item():
                raise ValueError("Replay tokens must be within the U0 vocabulary.")
        if any(
            step < 0 or step >= request.max_new_tokens for step in request.capture_steps
        ):
            raise ValueError("Capture indices must lie within the generation limit.")
        for runner in self.runners:
            runner.reset()
        device = self.runners[0].device
        conditional, unconditional = (_Branch(runner) for runner in self.runners)
        fixed_grid = not (request.scene_gen or request.transfer)
        grid_size = 64 if fixed_grid else None
        processor = UnbatchedClassifierFreeGuidanceLogitsForVisualTokenWithDifferentialTopKProcessor(
            guidance_scale=2.0 if request.scene_gen else 3.0,
            model=unconditional,
            tokenizer=self.tokenizer,
            unconditional_ids=request.unconditional_ids.to(device),
            use_cache=True,
            unconditional_type="no_text",
            target_height=grid_size,
            target_width=grid_size,
            force_same_image_size=fixed_grid,
            image_cfg_scale=1.0,
            use_differential_sampling=True,
            text_top_k=1024,
            text_top_p=0.9,
            text_temperature=1.0,
            image_top_k=5120,
            image_top_p=1.0,
            image_temperature=1.0,
            cfg_decay="none",
        )
        generated: list[int] = []
        traces: list[dict[str, Any]] = []
        reason = "length"
        query = request.input_ids.to(device)
        with torch.random.fork_rng(devices=[device.index]):
            _seed_request(device, request.seed)
            for step in range(request.max_new_tokens):
                raw = conditional.forward(query)
                scores = processor(conditional.history, raw.clone())
                if (
                    torch.isnan(scores).any().item()
                    or not torch.isfinite(scores).any().item()
                ):
                    raise RuntimeError(
                        "The U0 processor produced invalid sampling scores."
                    )
                sampling_scores = None
                if replay is None:
                    sampling_scores = (
                        _image_sampling_scores(scores, generated)
                        if fixed_grid
                        else scores
                    )
                    cutoff = sampling_scores.topk(131072, dim=-1).values[:, -1:]
                    sampling_scores = sampling_scores.masked_fill(
                        sampling_scores < cutoff, -torch.inf
                    )
                    if not torch.isfinite(sampling_scores).any().item():
                        raise RuntimeError(
                            "No eligible U0 sampling token remains before image completion."
                        )
                if step in request.capture_steps:
                    traces.append(
                        {
                            "step": step,
                            "conditional_logits": raw.detach().cpu(),
                            "unconditional_logits": (
                                None
                                if unconditional.last_logits is None
                                else unconditional.last_logits.detach().cpu()
                            ),
                            "processed_scores": scores.detach().cpu().clone(),
                            "sampling_scores": (
                                None
                                if sampling_scores is None
                                else sampling_scores.detach().cpu().clone()
                            ),
                        }
                    )
                if replay is None:
                    query = torch.multinomial(
                        sampling_scores.softmax(-1), num_samples=1
                    )
                else:
                    # Teacher forcing diagnoses numerical correctness; it is not sampling.
                    query = replay[step : step + 1].to(device).reshape(1, 1)
                token = int(query.item())
                if fixed_grid and token == EOS and not _image_trailer_ready(generated):
                    raise ValueError(
                        "EOS requires the complete fixed-image EOI and ESS trailer."
                    )
                generated.append(token)
                if step % 64 == 0:
                    logger.info("U0 generation tokens=%d", len(generated))
                if not fixed_grid and token == EOI:
                    reason = "image_end"
                    break
                if token == EOS:
                    reason = "eos"
                    break
        return UNISGenerationResult(
            generated_ids=torch.tensor(generated, dtype=torch.int64),
            stop_reason=reason,
            replay=replay is not None,
            conditional_cached_tokens=conditional.history.shape[1],
            unconditional_cached_tokens=(
                0 if unconditional.history is None else unconditional.history.shape[1]
            ),
            traces=tuple(traces),
        )

    def _generate_video(self, request: UNISVideoRequest) -> UNISGenerationResult:
        """Generate the Sequence span with sparse RoPE positions in the CFG branch."""
        prefix_length = request.input_ids.shape[1]
        positions = request.unconditional_position_ids.to(request.input_ids.device)
        if (
            positions.shape != request.unconditional_ids.shape
            or positions.dtype != torch.int64
            or positions[0, 0].item() < 0
            or positions[0, -1].item() != prefix_length - 1
            or (positions[:, 1:] <= positions[:, :-1]).any().item()
            or request.input_ids[0, -1].item() != BSS
            or not torch.equal(
                request.input_ids.gather(1, positions),
                request.unconditional_ids.to(request.input_ids.device),
            )
        ):
            raise ValueError("Video CFG must retain ordered prompt tokens through BSS.")

        for runner in self.runners:
            runner.reset()
        device = self.runners[0].device
        conditional, unconditional = (_Branch(runner) for runner in self.runners)
        video = VideoSequence(self.tokenizer.decode)
        reason = "length"
        generated: list[int] = []
        with torch.random.fork_rng(devices=[device.index]):
            _seed_request(device, request.seed)
            cond_scores = conditional.forward(request.input_ids.to(device))
            unc_scores = unconditional.forward(
                request.unconditional_ids.to(device), positions.to(device)
            )
            for step in range(request.max_new_tokens):
                token = video.sample(cond_scores, unc_scores)
                token_id = int(token.item())
                generated.append(token_id)
                sync_cfg = video.consume(token_id)
                if step % 64 == 0:
                    logger.info("U0 video generation tokens=%d", len(generated))
                if video.finished:
                    reason = "eos"
                    break
                if step + 1 == request.max_new_tokens:
                    break
                cond_scores = conditional.forward(token)
                if sync_cfg:
                    position = torch.full_like(token, prefix_length + step)
                    unc_scores = unconditional.forward(token, position)

        return UNISGenerationResult(
            generated_ids=torch.tensor(generated, dtype=torch.int64),
            stop_reason=reason,
            replay=False,
            conditional_cached_tokens=conditional.history.shape[1],
            unconditional_cached_tokens=unconditional.history.shape[1],
            image_codes=tuple(video.frames),
        )

    def close(self) -> None:
        """Close both runners and mark the scheduler as requiring setup."""
        for runner in self.runners:
            runner.close()
        self._ready = False


__all__ = ["UNISGenerationScheduler"]
