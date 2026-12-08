# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Generator attention with one padding, window, scaling, and dtype contract."""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

try:
    import flash_attn_interface
except ModuleNotFoundError:
    flash_attn_interface = None

try:
    import flash_attn
except ModuleNotFoundError:
    flash_attn = None


def sdpa_attention(
    q, k, v, *, q_lens=None, k_lens=None, dropout_p=0.0,
    softmax_scale=None, q_scale=None, causal=False, window_size=(-1, -1),
    dtype=torch.bfloat16,
):
    """BSHD attention using FlashAttention's bottom-right causal/window alignment."""
    output_dtype = q.dtype
    batch, query_length = q.shape[:2]
    key_length = k.shape[1]
    window_size = tuple(window_size or (-1, -1))
    mask = None
    native_causal = causal and query_length == key_length
    if q_lens is not None or k_lens is not None or window_size != (-1, -1) or (causal and not native_causal):
        query_lengths = (
            torch.full((batch,), query_length, device=q.device, dtype=torch.long)
            if q_lens is None else q_lens.to(device=q.device)
        )
        key_lengths = (
            torch.full((batch,), key_length, device=q.device, dtype=torch.long)
            if k_lens is None else k_lens.to(device=q.device)
        )
        query_positions = torch.arange(query_length, device=q.device)[None, :, None]
        key_positions = torch.arange(key_length, device=q.device)[None, None, :]
        mask = (query_positions < query_lengths[:, None, None]) & (key_positions < key_lengths[:, None, None])
        center = query_positions + (key_lengths - query_lengths)[:, None, None]
        left, right = window_size
        if left >= 0:
            mask = mask & (key_positions >= center - left)
        if right >= 0:
            mask = mask & (key_positions <= center + right)
        if causal:
            mask = mask & (key_positions <= center)
        mask = mask[:, None, :, :]
        native_causal = False
    q = q.transpose(1, 2).to(dtype)
    k = k.transpose(1, 2).to(dtype)
    v = v.transpose(1, 2).to(dtype)
    if q_scale is not None:
        q = q * q_scale
    if dropout_p == 0.0 and not native_causal and mask is None:
        from enactive.modeling.ops.attention.sdpa import sdpa_attention as _ops_sdpa_attention

        groups = max(1, q.shape[1] // k.shape[1]) if q.shape[1] != k.shape[1] else 1
        result = _ops_sdpa_attention(
            q,
            k,
            v,
            None,
            num_key_value_groups=groups,
            query_scale=softmax_scale,
        )
        return result.output.to(output_dtype)
    output = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, is_causal=native_causal,
        dropout_p=dropout_p, scale=softmax_scale, enable_gqa=q.shape[1] != k.shape[1],
    )
    return output.transpose(1, 2).contiguous().to(output_dtype)


def _flash_version(q, version, dropout_p, window_size, dtype):
    if version not in (None, 2, 3):
        raise ValueError(f"Unsupported FlashAttention version: {version}")
    if q.device.type != "cuda" or q.shape[-1] > 256 or dtype not in (torch.float16, torch.bfloat16):
        return None
    major, _ = torch.cuda.get_device_capability(q.device)
    if (version != 2 and flash_attn_interface is not None and major == 9
            and dropout_p == 0 and window_size == (-1, -1)):
        return 3
    if flash_attn is not None and major >= 8:
        return 2
    return None


def flash_attention(
    q, k, v, q_lens=None, k_lens=None, dropout_p=0.0,
    softmax_scale=None, q_scale=None, causal=False, window_size=(-1, -1),
    deterministic=False, dtype=torch.bfloat16, version=None,
):
    """Run a supported FlashAttention kernel, or equivalent PyTorch SDPA."""
    window_size = tuple(window_size or (-1, -1))
    selected = _flash_version(q, version, dropout_p, window_size, dtype)
    if selected is None:
        return sdpa_attention(
            q, k, v, q_lens=q_lens, k_lens=k_lens, dropout_p=dropout_p,
            softmax_scale=softmax_scale, q_scale=q_scale, causal=causal,
            window_size=window_size, dtype=dtype,
        )
    output_dtype = q.dtype
    batch, query_length, heads = q.shape[:3]
    key_length = k.shape[1]
    padded_queries = q_lens is not None
    padded_keys = k_lens is not None
    q_lens = (torch.full((batch,), query_length, device=q.device, dtype=torch.int32)
              if q_lens is None else q_lens.to(device=q.device, dtype=torch.int32))
    k_lens = (torch.full((batch,), key_length, device=q.device, dtype=torch.int32)
              if k_lens is None else k_lens.to(device=q.device, dtype=torch.int32))
    if padded_queries:
        q_mask = torch.arange(query_length, device=q.device)[None, :] < q_lens[:, None]
        q = q[q_mask]
    else:
        q = q.flatten(0, 1)
    if padded_keys:
        k_mask = torch.arange(key_length, device=q.device)[None, :] < k_lens[:, None]
        k, v = k[k_mask], v[k_mask]
    else:
        k, v = k.flatten(0, 1), v.flatten(0, 1)
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    if q_scale is not None:
        q = q * q_scale
    common = dict(
        q=q, k=k, v=v,
        cu_seqlens_q=torch.cat([q_lens.new_zeros(1), q_lens]).cumsum(0, dtype=torch.int32),
        cu_seqlens_k=torch.cat([k_lens.new_zeros(1), k_lens]).cumsum(0, dtype=torch.int32),
        max_seqlen_q=query_length, max_seqlen_k=key_length,
        softmax_scale=softmax_scale, causal=causal, deterministic=deterministic,
    )
    if selected == 3:
        output = flash_attn_interface.flash_attn_varlen_func(**common)[0]
    else:
        output = flash_attn.flash_attn_varlen_func(**common, dropout_p=dropout_p, window_size=window_size)
    if not padded_queries:
        return output.unflatten(0, (batch, query_length)).to(output_dtype)
    padded = output.new_zeros((batch, query_length, heads, output.shape[-1]))
    padded[q_mask] = output
    return padded.to(output_dtype)


class AttentionModule(torch.nn.Module):
    """Select a generator kernel without changing its attention semantics."""

    def __init__(
        self, num_heads, head_dim, dropout_p=0.0, softmax_scale=None,
        q_scale=None, causal=False, window_size=None, deterministic=False,
        dtype=torch.bfloat16, backend=None,
    ):
        super().__init__()
        self.backend = backend if backend is not None else os.environ.get("ATTENTION_BACKEND", "FA2")
        if self.backend not in {"torch", "FA2", "FA3", "TE"}:
            raise ValueError(f"Unsupported attention backend: {self.backend}")
        self.options = dict(
            dropout_p=dropout_p, softmax_scale=softmax_scale, q_scale=q_scale,
            causal=causal, window_size=tuple(window_size or (-1, -1)), dtype=dtype,
        )
        self.deterministic = deterministic
        self.attn_backend = None
        if self.backend == "TE":
            from enactive.modeling.models.generator.cudnn_attention import DotProductAttention

            self.attn_backend = DotProductAttention(
                num_attention_heads=num_heads, kv_channels=head_dim,
                qkv_format="bshd", attn_mask_type="causal" if causal else "no_mask",
                attention_dropout=dropout_p, deterministic=deterministic,
            )

    def forward(self, q, k, v, q_lens=None, k_lens=None):
        options = {
            **self.options,
            "dropout_p": self.options["dropout_p"] if self.training else 0.0,
        }
        if self.backend in {"FA2", "FA3"}:
            return flash_attention(
                q, k, v, q_lens=q_lens, k_lens=k_lens, **options,
                deterministic=self.deterministic, version=2 if self.backend == "FA2" else 3,
            )
        # The local TE wrapper only implements unpadded, default-scale attention.
        if (self.attn_backend is not None and q.device.type == "cuda"
                and self.options["dtype"] in (torch.float16, torch.bfloat16)
                and q_lens is None and k_lens is None
                and self.options["softmax_scale"] is None and self.options["q_scale"] is None
                and self.options["window_size"] == (-1, -1)
                and (not self.options["causal"] or q.shape[1] == k.shape[1])):
            return self.attn_backend(
                query_layer=q.to(self.options["dtype"]),
                key_layer=k.to(self.options["dtype"]),
                value_layer=v.to(self.options["dtype"]),
            ).to(q.dtype)
        return sdpa_attention(q, k, v, q_lens=q_lens, k_lens=k_lens, **options)
