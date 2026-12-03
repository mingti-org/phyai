"""Packed CFG branches and paged KV visibility for U1's causal, row and commit passes."""

from collections.abc import Sequence
from itertools import accumulate

import torch

from phyai.cache.kv_cache_pool import KVCachePool
from phyai.layers.attention.enums import AttnLayout, AttnMode
from phyai.layers.attention.paged import (
    PagedAttentionBackend,
    PagedAttnMetadata,
)
from phyai.layers.attention.shared import select_paged_backend
from phyai.models.xiaomi_u1.modeling_u1 import U1AttentionContext, U1ForCausalLM
from phyai.runtime.model_runner import ModelRunner


class U1ModelRunner(ModelRunner):
    def __init__(
        self,
        model: U1ForCausalLM,
        *,
        capacity: int,
    ) -> None:
        self.model = model
        self.config = model.config
        if not 0 < capacity <= self.config.max_position_embeddings:
            raise ValueError("KV capacity must lie within the model's position limit.")
        self.capacity = capacity
        self.device = model.embed_tokens.weight.device
        self.dtype = model.embed_tokens.weight.dtype
        self.pool: KVCachePool | None = None
        self.backends: dict[tuple[bool, int], PagedAttentionBackend] = {}
        self.length = 0
        self.left_padding: list[int] = []

    def setup(self) -> None:
        if self.pool is not None:
            raise RuntimeError("U1 runner is already set up.")
        self.pool = KVCachePool(
            num_layers=self.config.num_hidden_layers,
            num_slots=2 * self.capacity,
            num_kv_heads=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            device=self.device,
            dtype=self.dtype,
        )

    def reset(self) -> None:
        self.length = 0
        self.left_padding = []

    def close(self) -> None:
        self.reset()
        self.backends.clear()
        self.pool = None

    def _metadata(
        self,
        queries: list[int],
        visible: list[torch.Tensor],
    ) -> PagedAttnMetadata:
        def offsets(lengths: list[int]) -> torch.Tensor:
            return torch.tensor(
                list(accumulate(lengths, initial=0)),
                device=self.device,
                dtype=torch.int32,
            )

        cu_kv = offsets([slots.numel() for slots in visible])
        return PagedAttnMetadata(
            mode=AttnMode.PREFILL,
            layout=AttnLayout.RAGGED_3D,
            batch_size=len(queries),
            num_query_tokens=sum(queries),
            cu_seqlens_q=offsets(queries),
            cu_seqlens_kv=cu_kv,
            paged_kv_indptr=cu_kv,
            paged_kv_indices=torch.cat(visible).int(),
            paged_kv_last_page_len=torch.ones(
                len(queries), device=self.device, dtype=torch.int32
            ),
        )

    def _backend(self, causal: bool, batch: int) -> PagedAttentionBackend:
        key = (causal, batch)
        if key not in self.backends:
            attention = self.model.layers[0].attn
            proto = attention.causal if causal else attention.full
            backend = select_paged_backend(
                "attention_paged",
                proto,
                self,
                device=self.device,
                params_dtype=self.dtype,
                num_tokens=self.capacity,
                capture=False,
                runner_tag="xiaomi_u1",
            )
            backend.init_cuda_graph_state(
                max_batch_size=batch,
                max_num_tokens=batch * self.capacity,
                max_paged_kv_indices=batch * self.capacity,
                device=self.device,
                params_dtype=self.dtype,
                layer_proto=proto,
            )
            # FlashInfer fixes the packed Q limit on its first plan. Seed metadata
            # only; the same pool slots may appear in several read-only spans.
            if backend.name == "flashinfer":
                slots = torch.arange(
                    self.capacity, device=self.device, dtype=torch.int32
                )
                backend.init_forward_metadata(
                    self._metadata([self.capacity] * batch, [slots] * batch)
                )
            self.backends[key] = backend
        return self.backends[key]

    def _run(
        self,
        ids: torch.Tensor,
        pos: torch.Tensor,
        *,
        queries: list[int],
        visible: list[torch.Tensor],
        writes: list[torch.Tensor],
        causal: bool,
    ) -> torch.Tensor:
        if self.pool is None:
            raise RuntimeError("Call U1 runner setup before inference.")
        if ids.dtype not in (torch.long, torch.int32) or pos.dtype not in (
            torch.long,
            torch.int32,
        ):
            raise ValueError("Token IDs and RoPE positions must be integer tensors.")
        if not ((pos >= 0) & (pos < self.config.max_position_embeddings)).all():
            raise ValueError("RoPE position outside the configured context window.")
        backend = self._backend(causal, len(queries))
        meta = self._metadata(queries, visible)
        ctx = U1AttentionContext(
            causal=causal,
            backend=backend,
            plan=backend.init_forward_metadata(meta),
            kv_pool=self.pool,
            mode=meta.mode,
            layout=meta.layout,
            cu_seqlens_q=meta.cu_seqlens_q,
            cu_seqlens_kv=meta.cu_seqlens_kv,
            write_indices=torch.cat(writes),
        )
        return self.model(ids.to(self.device), pos.to(self.device), ctx)

    def _slots(self, branch: int, start: int, end: int) -> torch.Tensor:
        base = branch * self.capacity
        return torch.arange(
            base + start, base + end, device=self.device, dtype=torch.long
        )

    @torch.inference_mode()
    def prefill(
        self, input_ids: Sequence[torch.Tensor], position_ids: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """Start a new request and return the last hidden state of each unpadded prompt."""
        self.reset()
        if len(input_ids) not in (1, 2) or len(input_ids) != len(position_ids):
            raise ValueError("Expected one prompt or a conditional/unconditional pair.")
        for ids, pos in zip(input_ids, position_ids, strict=True):
            if (
                ids.ndim != 1
                or ids.shape != pos.shape
                or not 0 < ids.numel() <= self.capacity
            ):
                raise ValueError(
                    "A prompt requires matching nonempty 1D IDs/positions within KV capacity."
                )
        lengths = [ids.numel() for ids in input_ids]
        longest = max(lengths)
        padding = [longest - size for size in lengths]
        slots = [self._slots(b, start, longest) for b, start in enumerate(padding)]
        hidden = self._run(
            torch.cat(tuple(input_ids)),
            torch.cat(tuple(position_ids)),
            queries=lengths,
            visible=slots,
            writes=slots,
            causal=True,
        )
        self.left_padding = padding
        self.length = longest
        return hidden[[end - 1 for end in accumulate(lengths)]]

    @torch.inference_mode()
    def forward(
        self,
        ids: torch.Tensor,
        position_ids: torch.Tensor,
        mode: str = "causal",
        context_len: int | None = None,
    ) -> torch.Tensor:
        """Encode a causal suffix, a full visual row + control token, or a transient row-0 copy."""
        if not self.left_padding:
            raise RuntimeError("Prefill the U1 prompt before decoding.")
        if (
            ids.ndim != 2
            or ids.shape != position_ids.shape
            or ids.shape[0] != len(self.left_padding)
        ):
            raise ValueError(
                "Decode IDs and positions must both have shape [branches, tokens]."
            )
        batch, q = ids.shape
        end = self.length + q
        if not q or end > self.capacity:
            raise ValueError(
                "Decode or temporary commit span exceeds available KV capacity."
            )
        if mode not in ("causal", "row", "commit") or (mode == "row" and q < 2):
            raise ValueError(
                "Expected a causal suffix, a row followed by a control token, or a commit copy."
            )
        if mode == "commit" and (
            context_len is None
            or not max(self.left_padding) <= context_len <= self.length
        ):
            raise ValueError(
                "Commit requires a valid prefix length before the image payload."
            )
        queries: list[int] = []
        visible: list[torch.Tensor] = []
        writes: list[torch.Tensor] = []
        for b, start in enumerate(self.left_padding):
            new_slots = self._slots(b, self.length, end)
            writes.append(new_slots)
            if mode == "commit":
                # Write the re-encoded row beyond the live prefix and keep length
                # unchanged. The next real forward overwrites these scratch slots.
                prefix = self._slots(b, start, context_len)
                queries.append(q)
                visible.append(torch.cat((prefix, new_slots)))
            elif mode == "row":
                # Two query groups share the row's KV: only the trailing control
                # query sees its own token. All visual columns see the whole row.
                queries.extend((q - 1, 1))
                slots = self._slots(b, start, end)
                visible.extend((slots[:-1], slots))
            else:
                queries.append(q)
                visible.append(self._slots(b, start, end))
        hidden = self._run(
            ids.reshape(-1),
            position_ids.reshape(-1),
            queries=queries,
            visible=visible,
            writes=writes,
            causal=mode == "causal",
        )
        if mode != "commit":
            self.length = end
        return hidden.reshape(batch, q, self.config.hidden_size)

    def project_text(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.project_text(hidden)

    def project_visual(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.project_visual(hidden)
