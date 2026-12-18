"""Define rotary position embedding implementations."""

from __future__ import annotations

from phyai.kernel.facts import lib, attrs, dtype, shape, device
from phyai.kernel.opspec import Impl, OpSpec, Priority
from phyai.kernel.registry import Catalog
from phyai.kernel.predicate import all_of

ROPE = OpSpec(
    name="rope",
    dims=("tokens", "head_dim", "rotary_dim", "heads_q", "heads_k"),
    dtypes=("input",),
    attributes=("rope_type", "interleave"),
    optional_attributes=("rank",),
    # ``cos_sin_cache`` is the layer's ``(max_pos, rotary_dim)`` fp32
    # buffer: first half cos, second half sin.
    signature="(positions, q, k, cos_sin_cache) -> tuple[Tensor, Tensor]",
)


FLASHINFER_ROPE = all_of(
    lib.has("flashinfer"),
    device.vendor == "nvidia",
    dtype.input.in_({"bf16", "fp16"}),
    shape.rotary_dim == shape.head_dim,
)


AITER_ROPE = all_of(
    device.vendor == "amd",
    lib.has("phyai_kernel"),
    lib.has("aiter"),
    dtype.input.in_({"bf16", "fp16"}),
    shape.rotary_dim == shape.head_dim,
)


ILUVATAR_ROPE = all_of(
    device.vendor == "iluvatar",
    lib.has("phyai_kernel"),
    dtype.input.in_({"bf16", "fp16", "fp32"}),
    shape.rotary_dim > 0,
    shape.rotary_dim <= shape.head_dim,
    shape.rotary_dim % 2 == 0,
)


def _flatten_tokens(positions, q, k):
    """Normalize padded/ragged Q, K, positions to flat ``(nnz, H*D)`` / ``(nnz,)``."""
    head_dim = q.shape[-1]
    if q.dim() == 4:
        B, S, H_q = q.shape[0], q.shape[1], q.shape[2]
        H_k = k.shape[2]
        nnz = B * S
        flat_q = q.reshape(nnz, H_q * head_dim)
        flat_k = k.reshape(nnz, H_k * head_dim)
        pos = positions
        if pos.dim() == 1:
            if pos.shape[0] != S:
                raise ValueError(
                    f"1-D positions length {pos.shape[0]} does not "
                    f"match S={S} for 4-D q."
                )
            pos = pos.unsqueeze(0).expand(B, S)
        elif pos.shape != (B, S):
            raise ValueError(
                f"positions shape {tuple(pos.shape)} != (B, S)=({B}, {S})."
            )
        flat_pos = pos.reshape(nnz)
    else:  # 3-D
        nnz, H_q = q.shape[0], q.shape[1]
        H_k = k.shape[1]
        flat_q = q.reshape(nnz, H_q * head_dim)
        flat_k = k.reshape(nnz, H_k * head_dim)
        if positions.dim() != 1 or positions.shape[0] != nnz:
            raise ValueError(
                f"positions shape {tuple(positions.shape)} does not "
                f"match (nnz,)=({nnz},) for 3-D q."
            )
        flat_pos = positions
    return flat_pos, flat_q, flat_k


def _flashinfer(facts, params):
    # Import during preparation so selection can fall back on failure.
    import torch
    from flashinfer.rope import apply_rope_with_cos_sin_cache

    is_neox = not bool(facts.lookup("attrs.interleave"))

    def rope(positions, q, k, cos_sin_cache):
        flat_pos, flat_q, flat_k = _flatten_tokens(positions, q, k)
        q_out, k_out = apply_rope_with_cos_sin_cache(
            positions=flat_pos.contiguous().to(torch.int32),
            query=flat_q.contiguous(),
            key=flat_k.contiguous(),
            head_size=q.shape[-1],
            cos_sin_cache=cos_sin_cache,
            is_neox=is_neox,
        )
        return q_out.view(q.shape), k_out.view(k.shape)

    return rope


def _iluvatar(facts, params):
    from phyai_kernel.iluvatar.rope import rope_cached

    interleave = bool(facts.lookup("attrs.interleave"))

    def rope(positions, q, k, cos_sin_cache):
        flat_pos, flat_q, flat_k = _flatten_tokens(positions, q, k)
        q_out, k_out = rope_cached(
            flat_pos, flat_q, flat_k, cos_sin_cache, q.shape[-1], interleave
        )
        return q_out.view(q.shape), k_out.view(k.shape)

    return rope


def _aiter(facts, params):
    from phyai_kernel.aiter.rope import rope_cached

    interleave = bool(facts.lookup("attrs.interleave"))

    def rope(positions, q, k, cos_sin_cache):
        flat_pos, flat_q, flat_k = _flatten_tokens(positions, q, k)
        q_out, k_out = rope_cached(
            flat_pos, flat_q, flat_k, cos_sin_cache, q.shape[-1], interleave
        )
        return q_out.view(q.shape), k_out.view(k.shape)

    return rope


def _triton_rounded(facts, params):
    from phyai.layers.rotary_embedding import gather_cos_sin
    from phyai_kernel.triton.rotary_embedding import apply_rope_precomputed

    interleave = bool(facts.lookup("attrs.interleave"))
    fallback = _eager(facts, params)

    def rope(positions, q, k, cos_sin_cache):
        if q.dtype != k.dtype:
            return fallback(positions, q, k, cos_sin_cache)
        cos, sin = gather_cos_sin(cos_sin_cache, positions, interleave=interleave)
        return apply_rope_precomputed(q, k, cos, sin, interleave, round_input=True)

    return rope


def _eager(facts, params):
    # Import during preparation. The rotation helpers live with the layer's
    # other public RoPE math; reusing them here keeps the eager kernel and
    # the precomputed-cos/sin path numerically identical by construction.
    from phyai.layers.rotary_embedding import apply_rope, gather_cos_sin

    interleave = bool(facts.lookup("attrs.interleave"))

    def rope(positions, q, k, cos_sin_cache):
        cos, sin = gather_cos_sin(cos_sin_cache, positions, interleave=interleave)
        return apply_rope(
            q,
            k,
            cos,
            sin,
            interleave=interleave,
            rotary_dim=cos_sin_cache.shape[-1],
        )

    return rope


def register(catalog: Catalog) -> None:
    catalog.register_op(ROPE)
    catalog.register_many(
        (
            Impl(
                kernel_id="flashinfer.rope",
                op="rope",
                priority=Priority.OPTIMIZED + 2,
                when=FLASHINFER_ROPE,
                prepare=_flashinfer,
                metadata={"package": "flashinfer"},
            ),
            Impl(
                kernel_id="aiter.rope",
                op="rope",
                priority=Priority.OPTIMIZED + 2,
                when=AITER_ROPE,
                prepare=_aiter,
                metadata={"package": "aiter"},
            ),
            Impl(
                kernel_id="phyai_kernel.rope",
                op="rope",
                priority=Priority.OPTIMIZED,
                when=all_of(
                    device.vendor == "metax",
                    lib.has("phyai_kernel"),
                    dtype.input.in_({"bf16", "fp16"}),
                    shape.head_dim > 0,
                    shape.head_dim % 2 == 0,
                    shape.rotary_dim == shape.head_dim,
                ),
                prepare=_triton_rounded,
                metadata={"package": "phyai-kernel"},
            ),
            Impl(
                kernel_id="iluvatar.rope",
                op="rope",
                priority=Priority.OPTIMIZED + 2,
                when=ILUVATAR_ROPE,
                prepare=_iluvatar,
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="eager.rope",
                op="rope",
                priority=Priority.REFERENCE,
                reference=True,
                when=attrs.rope_type.is_set(),
                prepare=_eager,
                metadata={"package": "torch", "note": "eager reference"},
            ),
        )
    )


__all__ = ["ROPE", "register"]
