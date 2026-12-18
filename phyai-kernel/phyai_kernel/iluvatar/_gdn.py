"""Buffer and metadata contracts shared by both Iluvatar GDN kernels."""

import torch

from phyai_kernel.iluvatar.norm import _has_internal_overlap, _tensors_overlap

DTYPE = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}
INT_MAX = torch.iinfo(torch.int32).max


def prepare_buffers(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_state: torch.Tensor | None,
    output: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    state_indices: torch.Tensor | None = None,
    output_state_indices: torch.Tensor | None = None,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Validate launch shapes before writing either destination."""
    rank = 3 if cu_seqlens is not None else 4
    if (
        q.ndim != rank
        or k.shape != q.shape
        or v.ndim != rank
        or v.shape[:-2] != q.shape[:-2]
    ):
        raise ValueError(f"GDN expects matching {rank}D q, k and v token layouts.")
    h, dim_k = q.shape[-2:]
    hv, dim_v = v.shape[-2:]
    if not 0 < dim_k <= 256:
        raise ValueError(f"iluvatar GDN supports 0 < head_k_dim <= 256, got {dim_k}.")
    if min(h, hv, dim_v) <= 0 or hv % h:
        raise ValueError(
            "GDN requires positive head sizes and a multiple of key heads."
        )
    if (
        a.shape != v.shape[:-1]
        or b.shape != a.shape
        or a_log.shape != (hv,)
        or dt_bias.shape != (hv,)
    ):
        raise ValueError("GDN gate shapes must match the value heads.")
    if not q.is_cuda or any(x.device != q.device for x in (k, v, a, b, a_log, dt_bias)):
        raise ValueError("GDN inputs must be on the same CUDA device.")
    if q.dtype != k.dtype or v.dtype != q.dtype:
        raise ValueError("iluvatar GDN requires q, k, and v to have the same dtype.")
    if any(x.dtype not in DTYPE for x in (q, a, b, dt_bias)):
        raise TypeError("iluvatar GDN supports fp16, bf16, and fp32.")
    if a_log.dtype != torch.float32:
        raise ValueError("iluvatar GDN a_log must be float32.")

    batch = q.shape[0]
    if cu_seqlens is not None:
        if cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise ValueError("cu_seqlens must be a 1D int32 or int64 tensor.")
        batch = cu_seqlens.numel() - 1
        if batch < 0 or (not batch and q.shape[0]):
            raise ValueError("cu_seqlens must describe the packed tokens.")
    if q.numel() // (h * dim_k) > INT_MAX:
        raise ValueError("GDN token count exceeds int32 indexing.")
    for indices in (state_indices, output_state_indices):
        if indices is not None and (
            indices.shape != (batch,) or indices.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "GDN slot indices must be int32 or int64 with one entry per sequence."
            )
    for name, state, indexed in (
        ("initial_state", initial_state, state_indices is not None),
        (
            "output_state",
            output_state,
            state_indices is not None or output_state_indices is not None,
        ),
    ):
        if state is None:
            continue
        if state.dtype != torch.float32:
            raise ValueError(f"iluvatar GDN {name} must be float32.")
        rows = state.size(0) if indexed and state.ndim else batch
        if (
            rows > INT_MAX
            or state.shape != (rows, hv, dim_v, dim_k)
            or state.device != q.device
        ):
            raise ValueError(
                f"GDN {name} must have shape {(rows, hv, dim_v, dim_k)} on {q.device}."
            )

    inputs = (
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        cu_seqlens,
        state_indices,
        output_state_indices,
    )
    if output_state is not None:
        if _has_internal_overlap(output_state) or any(
            x is not None and _tensors_overlap(output_state, x) for x in inputs
        ):
            raise ValueError(
                "GDN output_state must be writable and separate from token inputs."
            )
    if output is None:
        output = buf = torch.empty_like(v, memory_format=torch.contiguous_format)
    else:
        if output.shape != v.shape or output.device != q.device:
            raise ValueError(
                f"GDN output must have shape {tuple(v.shape)} on {q.device}."
            )
        if _has_internal_overlap(output) or (
            output_state is not None and _tensors_overlap(output, output_state)
        ):
            raise ValueError(
                "GDN output must be writable and separate from output_state."
            )
        buf = output
        if (
            not output.is_contiguous()
            or output.dtype != q.dtype
            or any(
                x is not None and _tensors_overlap(output, x)
                for x in (*inputs, initial_state)
            )
        ):
            buf = torch.empty_like(v, memory_format=torch.contiguous_format)
    return batch, output, buf


def checked_offsets(
    cu: torch.Tensor, tokens: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Validate before narrowing, including on every graph replay.

    An invalid device batch becomes all -1: no active chunks, no state
    writes. Callers clear token output so stale replay results cannot escape.
    """
    valid = (cu[0] == 0) & (cu[-1] == tokens) & (cu[1:] >= cu[:-1]).all()
    if cu.is_cpu:
        if not valid:
            raise ValueError(
                "cu_seqlens must be nondecreasing from zero to the token count."
            )
    else:
        cu = torch.where(valid, cu, -1)
    return cu.to(device=device, dtype=dtype).contiguous()


def slot_indices(
    indices: torch.Tensor | None, device: torch.device
) -> torch.Tensor | None:
    if indices is None:
        return None
    if indices.dtype == torch.int64:
        # Large values must not wrap into a live slot during conversion.
        indices = indices.clamp(-1, INT_MAX)
    return indices.to(device=device, dtype=torch.int32).contiguous()
