"""Iluvatar ixinfer FMHA adapters (paged-KV, ragged varlen, and padded).

ixinfer is Iluvatar's own FMHA library. Paged prefill calls
``cuinferFmhaFwdLseFunc``, cacheless ragged prefill calls
``cuinferFmhaFwdFunc``, and cacheless padded prefill calls
``cuinferFmhaFwdFp16UnpadEQLenFuncV2``.
"""

from __future__ import annotations

import ctypes
import subprocess
import threading
import weakref
from pathlib import Path

import torch
import torch.nn.functional as F

from ._library import corex_root, load_jit_library, source_fingerprint
from .availability import resolve_cuinfer

_HALF = {torch.float16: 2, torch.bfloat16: 9}  # CUINFER_DATA_HALF / BFLOAT16
_MASK_DTYPES = {
    torch.float32: 0,
    torch.float16: 2,
    torch.int32: 4,
    torch.bfloat16: 9,
    torch.bool: 10,
}
_MASKED_PADDED_HEAD_DIMS = (32, 64, 96, 128, 192, 256)
_lib = None
_lib_lock = threading.Lock()


def _compile_fmha(source: Path, binary: Path, *, corex: str) -> None:
    cuinfer = resolve_cuinfer(corex)
    if cuinfer is None:
        raise RuntimeError("Cannot load libcuinfer.so for ixinfer FMHA")
    subprocess.check_call(
        [
            "g++",
            "-shared",
            "-fPIC",
            "-O2",
            "-std=c++20",
            f"-I{corex}/include",
            str(source),
            "-o",
            str(binary),
            f"-L{corex}/lib64",
            f"-L{corex}/lib",
            cuinfer if Path(cuinfer).is_absolute() else "-lcuinfer",
            "-lcudart",
            f"-Wl,-rpath,{corex}/lib64:{corex}/lib",
        ]
    )


def _load() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    with _lib_lock:
        if _lib is not None:
            return _lib
        here = Path(__file__).resolve().parent
        source = here / "csrc" / "fmha.cpp"
        corex = corex_root()
        tag = source_fingerprint([source], f"corex={corex};std=c++20")
        _lib = load_jit_library(
            f"_fmha_{tag}.so",
            lambda tmp: _compile_fmha(source, tmp, corex=corex),
            _bind_fmha,
        )
        return _lib


def _bind_fmha(lib: ctypes.CDLL) -> None:
    lib.phyai_iluvatar_fmha_paged.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.phyai_iluvatar_fmha_paged.restype = ctypes.c_int
    lib.phyai_iluvatar_fmha_ragged.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.phyai_iluvatar_fmha_ragged.restype = ctypes.c_int
    lib.phyai_iluvatar_fmha_padded.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.phyai_iluvatar_fmha_padded.restype = ctypes.c_int


def _ivec(values: list[int]):
    return (ctypes.c_int * len(values))(*values)


def _svec(values: list[int]):
    return (ctypes.c_size_t * len(values))(*values)


def _shape(tensor: torch.Tensor) -> list[int]:
    return [int(n) for n in tensor.shape]


def _stride(tensor: torch.Tensor) -> list[int]:
    shape = tensor.shape
    stride = [int(n) for n in tensor.stride()]
    if not shape:
        return stride
    if shape[-1] == 1:
        stride[-1] = 1
    for i in range(len(shape) - 2, -1, -1):
        if shape[i] == 1:
            stride[i] = max(1, int(shape[i + 1]) * stride[i + 1])
    return stride


def _as_int32(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype != torch.int32:
        tensor = tensor.to(torch.int32)
    return tensor.contiguous()


_NATIVE_PAGES = (16, 32, 64, 128, 256)
_PACK_PAGE = 16
_cudart = None
_write_seq_counter = 0
_default_write_seq = 0
_cache_write_seq: dict[int, int] = {}
# Replay bypasses Python and can outlive both the pack state and the views
# passed to capture. Disable eager reuse until the pool storage is released.
_captured_storages: weakref.WeakSet[torch.UntypedStorage] = weakref.WeakSet()


def _load_cudart():
    global _cudart
    if _cudart is not None:
        return _cudart
    corex = corex_root()
    try:
        lib = ctypes.CDLL(f"{corex}/lib64/libcudart.so")
    except OSError:
        lib = ctypes.CDLL(f"{corex}/lib/libcudart.so")
    lib.cudaStreamGetCaptureInfo_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.cudaStreamGetCaptureInfo_v2.restype = ctypes.c_int
    lib.cudaGraphGetNodes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.cudaGraphGetNodes.restype = ctypes.c_int
    _cudart = lib
    return lib


def _capture_graph_info(device: torch.device) -> tuple[int, int, int]:
    """Return ``(graph_ptr, capture_id, num_nodes)`` for the currently capturing stream."""
    try:
        cudart = _load_cudart()
        status = ctypes.c_int(0)
        cid = ctypes.c_ulonglong(0)
        graph = ctypes.c_void_p(0)
        stream = torch.cuda.current_stream(device).cuda_stream
        if (
            cudart.cudaStreamGetCaptureInfo_v2(
                stream,
                ctypes.byref(status),
                ctypes.byref(cid),
                ctypes.byref(graph),
                None,
                None,
            )
            != 0
            or not graph.value
        ):
            return 0, 0, -1
        count = ctypes.c_size_t(0)
        if cudart.cudaGraphGetNodes(graph, None, ctypes.byref(count)) != 0:
            return int(graph.value), int(cid.value), -1
        return int(graph.value), int(cid.value), int(count.value)
    except (OSError, AttributeError):
        return 0, 0, -1


def _cache_write_stamp(k_cache: torch.Tensor, v_cache: torch.Tensor) -> int:
    return max(
        _cache_write_seq.get(k_cache.untyped_storage().data_ptr(), _default_write_seq),
        _cache_write_seq.get(v_cache.untyped_storage().data_ptr(), _default_write_seq),
    )


def _notify_cache_write(k_cache: torch.Tensor, v_cache: torch.Tensor) -> int:
    global _write_seq_counter, _default_write_seq
    if torch.cuda.is_current_stream_capturing():
        _captured_storages.add(k_cache.untyped_storage())
        _captured_storages.add(v_cache.untyped_storage())
    _write_seq_counter += 1
    if len(_cache_write_seq) >= 4096:
        # An evicted pool must not match a read-only pack from before the clear.
        _default_write_seq = _write_seq_counter
        _cache_write_seq.clear()
    _cache_write_seq[k_cache.untyped_storage().data_ptr()] = _write_seq_counter
    _cache_write_seq[v_cache.untyped_storage().data_ptr()] = _write_seq_counter
    return _write_seq_counter


class PagePackState:
    """Reused page-size-1 packs for one attention backend.

    A full pack gathers every attended token. Later calls with the same
    page table only rewrite ``dirty_slots`` — the slots ``write_kv`` just
    updated. The caller invalidates the state when any other slot changes
    or the page table itself changes.

    During CUDA-graph capture, ``capture_entries`` tracks packs created
    within the active capture so multi-step loops (e.g. Euler action experts)
    record one full pack on step 0 and fused write+refresh kernels on later
    steps of the same graph.
    """

    def __init__(self) -> None:
        self.generation = 0
        self.entries: dict[object, _PackedPages] = {}
        self.capture_entries: dict[object, _PackedPages] = {}
        self.last_capture_id = 0
        self.last_capture_nodes = -1
        self.full_packs = 0
        self.refreshes = 0

    def invalidate(self) -> None:
        self.generation += 1
        self.entries.clear()
        self.capture_entries.clear()
        self.last_capture_id = 0
        self.last_capture_nodes = -1


class _PackedPages:
    def __init__(
        self,
        *,
        generation: int,
        k_ptr: int,
        v_ptr: int,
        indptr_ptr: int,
        indices_ptr: int,
        last_ptr: int,
        batch: int,
        tokens_k: torch.Tensor,
        tokens_v: torch.Tensor,
        packed_k: torch.Tensor,
        packed_v: torch.Tensor,
        table: torch.Tensor,
        cu_k: torch.Tensor,
        block_offsets: torch.Tensor,
        slot_to_pos: torch.Tensor,
        pos_next: torch.Tensor,
        slot_seen: torch.Tensor,
        max_k: int,
        write_seq: int = 0,
        graph_ptr: int = 0,
        capture_id: int = 0,
        capture_nodes: int = -1,
    ) -> None:
        self.generation = generation
        self.k_ptr = k_ptr
        self.v_ptr = v_ptr
        self.indptr_ptr = indptr_ptr
        self.indices_ptr = indices_ptr
        self.last_ptr = last_ptr
        self.batch = batch
        self.tokens_k = tokens_k
        self.tokens_v = tokens_v
        self.packed_k = packed_k
        self.packed_v = packed_v
        self.table = table
        self.cu_k = cu_k
        self.block_offsets = block_offsets
        self.slot_to_pos = slot_to_pos
        self.pos_next = pos_next
        self.slot_seen = slot_seen
        self.max_k = max_k
        self.write_seq = write_seq
        self.graph_ptr = graph_ptr
        self.capture_id = capture_id
        self.capture_nodes = capture_nodes


def _block_table(
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    page_size: int,
    max_seqlen_kv: int,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Ragged FlashInfer pages -> ixinfer's rectangular block table and cu_seqlens_k."""

    batch = kv_indptr.numel() - 1
    counts = (kv_indptr[1:] - kv_indptr[:-1]).to(torch.int32)
    last = kv_last_page_lens[:batch].to(torch.int32)
    zero = torch.zeros((), dtype=torch.int32, device=counts.device)
    kv_lens = torch.where(counts > 0, (counts - 1) * page_size + last, zero)
    cu_k = torch.empty(batch + 1, dtype=torch.int32, device=counts.device)
    cu_k[0] = 0
    if batch:
        cu_k[1:] = torch.cumsum(kv_lens, dim=0)
    # Width is the caller's upper bound, so this stays on device.
    width = max(1, (int(max_seqlen_kv) + page_size - 1) // page_size)
    if kv_indices.numel() == 0:
        table = torch.zeros((batch, width), dtype=torch.int32, device=counts.device)
        return table, cu_k, int(max_seqlen_kv), width
    columns = torch.arange(width, device=counts.device)
    pos = kv_indptr[:-1].unsqueeze(1) + columns.unsqueeze(0)
    valid = columns.unsqueeze(0) < counts.unsqueeze(1)
    gathered = kv_indices[pos.clamp(max=kv_indices.numel() - 1).long()]
    table = torch.where(valid, gathered.to(torch.int32), zero).contiguous()
    return table, cu_k, int(max_seqlen_kv), width


def _prep_kv_write_inputs(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_indices: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int, int, int, int]:
    if k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError(
            "k_cache and v_cache must be 4-D (num_slots, 1, num_kv_heads, head_dim)."
        )
    if k_cache.shape != v_cache.shape:
        raise ValueError(
            f"k_cache shape {tuple(k_cache.shape)} != v_cache shape {tuple(v_cache.shape)}."
        )
    if k_cache.shape[1] != 1:
        raise ValueError(
            f"write_kv_unit requires page_size == 1, got {k_cache.shape[1]}."
        )
    if k_cache.dtype != v_cache.dtype:
        raise ValueError(
            f"k_cache dtype {k_cache.dtype} != v_cache dtype {v_cache.dtype}."
        )
    if not k_cache.is_contiguous() or not v_cache.is_contiguous():
        raise ValueError("k_cache and v_cache must be contiguous.")
    if slot_indices.ndim != 1:
        raise ValueError(
            f"slot_indices must be 1-D, got shape {tuple(slot_indices.shape)}."
        )
    if slot_indices.device != k_cache.device or slot_indices.dtype != torch.int64:
        slot_indices = slot_indices.to(device=k_cache.device, dtype=torch.int64)
    if not slot_indices.is_contiguous():
        slot_indices = slot_indices.contiguous()
    n = int(slot_indices.shape[0])
    num_slots = int(k_cache.shape[0])
    kv_heads, head_dim = int(k_cache.shape[2]), int(k_cache.shape[3])
    expected = (n, kv_heads, head_dim)
    if tuple(k.shape) != expected or tuple(v.shape) != expected:
        raise ValueError(
            f"k/v must have shape (N, num_kv_heads, head_dim)={expected}; "
            f"got k={tuple(k.shape)}, v={tuple(v.shape)}."
        )
    if k.dtype != k_cache.dtype:
        k = k.to(k_cache.dtype)
    if v.dtype != v_cache.dtype:
        v = v.to(v_cache.dtype)
    if k.stride(2) != 1:
        k = k.contiguous()
    if v.stride(2) != 1:
        v = v.contiguous()
    elem_bytes = int(k_cache.element_size())
    head_bytes = head_dim * elem_bytes
    return (
        slot_indices,
        k,
        v,
        n,
        num_slots,
        kv_heads,
        head_bytes,
        int(k.stride(0)) * elem_bytes,
        int(k.stride(1)) * elem_bytes,
        int(v.stride(0)) * elem_bytes,
        int(v.stride(1)) * elem_bytes,
    )


def write_kv_unit(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_indices: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> None:
    """Scatter ``k`` and ``v`` into page-size-1 ``k_cache`` / ``v_cache``."""
    from ._library import load as load_kernels

    (
        slots,
        k_in,
        v_in,
        n,
        num_slots,
        kv_heads,
        head_bytes,
        sk0,
        sk1,
        sv0,
        sv1,
    ) = _prep_kv_write_inputs(k_cache, v_cache, slot_indices, k, v)
    if n == 0:
        return
    status = load_kernels().phyai_iluvatar_write_kv_unit(
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        slots.data_ptr(),
        k_in.data_ptr(),
        v_in.data_ptr(),
        n,
        num_slots,
        kv_heads,
        head_bytes,
        sk0,
        sk1,
        sv0,
        sv1,
        torch.cuda.current_stream(k_cache.device).cuda_stream,
    )
    if status != 0:
        raise RuntimeError(f"iluvatar write_kv_unit failed with CUDA error {status}")
    _notify_cache_write(k_cache, v_cache)


def _write_kv_and_refresh_packed(
    entry: _PackedPages,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_indices: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> None:
    """Scatter ``k``/``v`` into cache and update matching packed rows in one kernel."""
    from ._library import load as load_kernels

    (
        slots,
        k_in,
        v_in,
        n,
        num_slots,
        kv_heads,
        head_bytes,
        sk0,
        sk1,
        sv0,
        sv1,
    ) = _prep_kv_write_inputs(k_cache, v_cache, slot_indices, k, v)
    if n == 0:
        return
    status = load_kernels().phyai_iluvatar_write_kv_and_refresh_unit_pages(
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        entry.tokens_k.data_ptr(),
        entry.tokens_v.data_ptr(),
        entry.slot_to_pos.data_ptr(),
        entry.pos_next.data_ptr(),
        slots.data_ptr(),
        k_in.data_ptr(),
        v_in.data_ptr(),
        n,
        num_slots,
        kv_heads,
        head_bytes,
        sk0,
        sk1,
        sv0,
        sv1,
        torch.cuda.current_stream(k_cache.device).cuda_stream,
    )
    if status != 0:
        raise RuntimeError(
            f"iluvatar write_kv_and_refresh_unit_pages failed with CUDA error {status}"
        )
    entry.write_seq = _notify_cache_write(k_cache, v_cache)


def _pack_unit_pages(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    max_seqlen_kv: int,
) -> _PackedPages | None:
    """Pack page-size-1 tokens into the 16-token pages ixinfer accepts.

    Packed K/V use at most ``kv_indices.numel() + 16 * batch`` rows each.
    The rectangular block table uses ``batch * ceil(max_seqlen_kv / 16)``
    entries. The planner supplies total index capacity as the per-sequence
    bound, so the table can grow quadratically with batch size.
    """
    from ._library import load as load_kernels

    batch = kv_indptr.numel() - 1
    kv_indices_len = int(kv_indices.numel())
    if batch == 0 or kv_indices_len == 0 or int(max_seqlen_kv) <= 0:
        return None
    device = k_cache.device
    num_slots = int(k_cache.shape[0])
    kv_heads, dim = int(k_cache.shape[2]), int(k_cache.shape[3])
    max_blocks = max(1, (int(max_seqlen_kv) + _PACK_PAGE - 1) // _PACK_PAGE)
    max_tokens = max_blocks * _PACK_PAGE
    cap_blocks = max(1, min(batch * max_blocks, (kv_indices_len // _PACK_PAGE) + batch))
    total_tokens = cap_blocks * _PACK_PAGE
    row_bytes = kv_heads * dim * int(k_cache.element_size())

    tokens_k = torch.empty(
        total_tokens, kv_heads, dim, dtype=k_cache.dtype, device=device
    )
    tokens_v = torch.empty(
        total_tokens, kv_heads, dim, dtype=v_cache.dtype, device=device
    )
    cu_k = torch.empty(batch + 1, dtype=torch.int32, device=device)
    block_offsets = torch.empty(batch + 1, dtype=torch.int32, device=device)
    table = torch.empty((batch, max_blocks), dtype=torch.int32, device=device)
    slot_to_pos = torch.empty(num_slots, dtype=torch.int32, device=device)
    pos_next = torch.empty(total_tokens, dtype=torch.int32, device=device)
    slot_seen = torch.zeros(num_slots, dtype=torch.int32, device=device)

    status = load_kernels().phyai_iluvatar_pack_unit_pages(
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        kv_indptr.data_ptr(),
        kv_indices.data_ptr(),
        kv_last_page_lens.data_ptr(),
        tokens_k.data_ptr(),
        tokens_v.data_ptr(),
        cu_k.data_ptr(),
        block_offsets.data_ptr(),
        table.data_ptr(),
        slot_to_pos.data_ptr(),
        pos_next.data_ptr(),
        batch,
        max_blocks,
        max_tokens,
        cap_blocks,
        kv_indices_len,
        num_slots,
        row_bytes,
        torch.cuda.current_stream(device).cuda_stream,
    )
    if status != 0:
        raise RuntimeError(f"iluvatar pack_unit_pages failed with CUDA error {status}")

    row = kv_heads * dim
    packed_k = tokens_k.as_strided(
        (cap_blocks, kv_heads, _PACK_PAGE, dim),
        (_PACK_PAGE * row, dim, row, 1),
    )
    packed_v = tokens_v.as_strided(
        (cap_blocks, kv_heads, _PACK_PAGE, dim),
        (_PACK_PAGE * row, dim, row, 1),
    )
    return _PackedPages(
        generation=-1,
        k_ptr=k_cache.data_ptr(),
        v_ptr=v_cache.data_ptr(),
        indptr_ptr=kv_indptr.data_ptr(),
        indices_ptr=kv_indices.data_ptr(),
        last_ptr=kv_last_page_lens.data_ptr(),
        batch=batch,
        tokens_k=tokens_k,
        tokens_v=tokens_v,
        packed_k=packed_k,
        packed_v=packed_v,
        table=table,
        cu_k=cu_k,
        block_offsets=block_offsets,
        slot_to_pos=slot_to_pos,
        pos_next=pos_next,
        slot_seen=slot_seen,
        max_k=int(max_seqlen_kv),
    )


def _refresh_packed(
    entry: _PackedPages,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    dirty_slots: torch.Tensor,
) -> None:
    """Write the just-updated cache slots back into an existing pack."""
    from ._library import load as load_kernels

    if dirty_slots.numel() == 0:
        return
    slots = dirty_slots
    if slots.dtype != torch.int64:
        slots = slots.to(torch.int64)
    if not slots.is_contiguous():
        slots = slots.contiguous()
    row_bytes = (
        int(k_cache.shape[2]) * int(k_cache.shape[3]) * int(k_cache.element_size())
    )
    status = load_kernels().phyai_iluvatar_refresh_unit_pages(
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        entry.tokens_k.data_ptr(),
        entry.tokens_v.data_ptr(),
        entry.slot_to_pos.data_ptr(),
        entry.pos_next.data_ptr(),
        entry.slot_seen.data_ptr(),
        slots.data_ptr(),
        int(slots.numel()),
        int(k_cache.shape[0]),
        row_bytes,
        torch.cuda.current_stream(k_cache.device).cuda_stream,
    )
    if status != 0:
        raise RuntimeError(
            f"iluvatar refresh_unit_pages failed with CUDA error {status}"
        )


def _entry_matches(
    entry: _PackedPages | None,
    *,
    generation: int,
    k_ptr: int,
    v_ptr: int,
    indptr_ptr: int,
    indices_ptr: int,
    last_ptr: int,
    batch: int,
    max_k: int,
    cur_write_seq: int,
) -> bool:
    return (
        entry is not None
        and entry.generation == generation
        and entry.k_ptr == k_ptr
        and entry.v_ptr == v_ptr
        and entry.indptr_ptr == indptr_ptr
        and entry.indices_ptr == indices_ptr
        and entry.last_ptr == last_ptr
        and entry.batch == batch
        and entry.max_k == max_k
        and entry.write_seq == cur_write_seq
    )


def _resolve_unit_pack(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    max_seqlen_kv: int,
    pack_state: PagePackState | None,
    pack_key: object,
    dirty_slots: torch.Tensor | None,
    new_k: torch.Tensor | None = None,
    new_v: torch.Tensor | None = None,
) -> _PackedPages | None:
    capturing = torch.cuda.is_current_stream_capturing()
    k_ptr = k_cache.data_ptr()
    v_ptr = v_cache.data_ptr()
    indptr_ptr = kv_indptr.data_ptr()
    indices_ptr = kv_indices.data_ptr()
    last_ptr = kv_last_page_lens.data_ptr()
    batch = kv_indptr.numel() - 1
    max_k = int(max_seqlen_kv)
    has_new_kv = new_k is not None and new_v is not None and dirty_slots is not None
    cur_write_seq = _cache_write_stamp(k_cache, v_cache)
    has_captured_writer = not capturing and (
        k_cache.untyped_storage() in _captured_storages
        or v_cache.untyped_storage() in _captured_storages
    )

    if not capturing and pack_state is not None:
        pack_state.capture_entries.clear()
        pack_state.last_capture_id = 0
        pack_state.last_capture_nodes = -1

    if pack_state is not None and pack_key is not None and dirty_slots is not None:
        if capturing:
            graph_ptr, capture_id, num_nodes = _capture_graph_info(k_cache.device)
            if (
                capture_id != 0
                and pack_state.last_capture_id != 0
                and capture_id != pack_state.last_capture_id
            ) or (
                num_nodes >= 0
                and pack_state.last_capture_nodes >= 0
                and num_nodes < pack_state.last_capture_nodes
            ):
                pack_state.capture_entries.clear()
                pack_state.last_capture_id = 0
                pack_state.last_capture_nodes = -1
            entry = pack_state.capture_entries.get(pack_key)
            same_capture = (
                entry is not None
                and graph_ptr != 0
                and num_nodes >= 0
                and entry.graph_ptr == graph_ptr
                and (capture_id == 0 or entry.capture_id == capture_id)
                and entry.capture_nodes >= 0
                and num_nodes >= entry.capture_nodes
            )
            if same_capture and _entry_matches(
                entry,
                generation=pack_state.generation,
                k_ptr=k_ptr,
                v_ptr=v_ptr,
                indptr_ptr=indptr_ptr,
                indices_ptr=indices_ptr,
                last_ptr=last_ptr,
                batch=batch,
                max_k=max_k,
                cur_write_seq=cur_write_seq,
            ):
                if has_new_kv:
                    _write_kv_and_refresh_packed(
                        entry, k_cache, v_cache, dirty_slots, new_k, new_v
                    )
                else:
                    _refresh_packed(entry, k_cache, v_cache, dirty_slots)
                _, cid_after, nodes_after = _capture_graph_info(k_cache.device)
                entry.capture_id = cid_after
                entry.capture_nodes = nodes_after
                pack_state.last_capture_id = cid_after
                pack_state.last_capture_nodes = nodes_after
                pack_state.refreshes += 1
                return entry
        elif has_captured_writer:
            pack_state.entries.pop(pack_key, None)
        else:
            entry = pack_state.entries.get(pack_key)
            if _entry_matches(
                entry,
                generation=pack_state.generation,
                k_ptr=k_ptr,
                v_ptr=v_ptr,
                indptr_ptr=indptr_ptr,
                indices_ptr=indices_ptr,
                last_ptr=last_ptr,
                batch=batch,
                max_k=max_k,
                cur_write_seq=cur_write_seq,
            ):
                if has_new_kv:
                    _write_kv_and_refresh_packed(
                        entry, k_cache, v_cache, dirty_slots, new_k, new_v
                    )
                else:
                    _refresh_packed(entry, k_cache, v_cache, dirty_slots)
                pack_state.refreshes += 1
                return entry

    if has_new_kv:
        write_kv_unit(k_cache, v_cache, dirty_slots, new_k, new_v)
        cur_write_seq = _cache_write_stamp(k_cache, v_cache)

    packed = _pack_unit_pages(
        k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_lens, max_k
    )
    if packed is None:
        return None
    if pack_state is not None and pack_key is not None:
        packed.generation = pack_state.generation
        packed.write_seq = cur_write_seq
        if capturing:
            graph_ptr, cid_after, nodes_after = _capture_graph_info(k_cache.device)
            if graph_ptr != 0 and nodes_after >= 0:
                packed.graph_ptr = graph_ptr
                packed.capture_id = cid_after
                packed.capture_nodes = nodes_after
                pack_state.last_capture_id = cid_after
                pack_state.last_capture_nodes = nodes_after
                pack_state.capture_entries[pack_key] = packed
        elif has_captured_writer:
            pack_state.entries.pop(pack_key, None)
        else:
            pack_state.entries[pack_key] = packed
        pack_state.full_packs += 1
    return packed


def batch_prefill_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    softmax_scale: float,
    causal: bool,
    *,
    pack_state: PagePackState | None = None,
    pack_key: object = None,
    dirty_slots: torch.Tensor | None = None,
    new_k: torch.Tensor | None = None,
    new_v: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend ragged ``q (tokens, H, D)`` to the paged KV cache.

    ``k_cache`` / ``v_cache`` are ``(pages, page_size, kv_heads, head_dim)``,
    the same layout as the paged pool. ixinfer reads pages of 16, 32, 64,
    128, or 256 as ``(pages, kv_heads, page_size, head_dim)``. A page size of
    1, which is what the paged pool uses, is packed into pages of 16 first.
    ``max_seqlen_q`` / ``max_seqlen_kv`` are host upper bounds; the real
    lengths still come from the cumulative sequence tensors.

    ``pack_state`` keeps that pack. A later call with the same ``pack_key``
    rewrites only ``dirty_slots`` instead of gathering the whole sequence.
    """

    if q.ndim != 3:
        raise ValueError(f"q must be (tokens, heads, dim), got {tuple(q.shape)}")
    if k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError(
            "k_cache and v_cache must be (pages, page_size, kv_heads, head_dim)"
        )
    if q.dtype not in _HALF:
        raise ValueError(f"ixinfer FMHA supports fp16 and bf16, got {q.dtype}")
    if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
        raise ValueError("k_cache and v_cache must match q's dtype")
    if k_cache.shape != v_cache.shape:
        raise ValueError(
            f"k_cache shape {tuple(k_cache.shape)} != v_cache shape {tuple(v_cache.shape)}."
        )
    if q.shape[-1] % 2 or k_cache.shape[-1] % 2:
        raise ValueError("ixinfer FMHA requires an even head dim")
    if k_cache.shape[-1] != q.shape[-1]:
        raise ValueError("k_cache head dim must match q")

    page_size = int(k_cache.shape[1])
    if (new_k is not None or new_v is not None) and (
        new_k is None or new_v is None or dirty_slots is None or page_size != 1
    ):
        raise ValueError(
            "Deferred writes require new_k, new_v, dirty_slots and page_size == 1"
        )
    cu_q = _as_int32(cu_seqlens_q)
    indptr = _as_int32(kv_indptr)
    indices = _as_int32(kv_indices)
    last_lens = _as_int32(kv_last_page_lens)
    if page_size == 1:
        packed = _resolve_unit_pack(
            k_cache,
            v_cache,
            indptr,
            indices,
            last_lens,
            int(max_seqlen_kv),
            pack_state,
            pack_key,
            dirty_slots,
            new_k=new_k,
            new_v=new_v,
        )
        if packed is None:
            return torch.zeros_like(q)
        k, v, table, cu_k, max_k = (
            packed.packed_k,
            packed.packed_v,
            packed.table,
            packed.cu_k,
            packed.max_k,
        )
    elif page_size in _NATIVE_PAGES:
        if (
            q.shape[0] == 0
            or int(max_seqlen_q) == 0
            or int(max_seqlen_kv) == 0
            or indices.numel() == 0
        ):
            return torch.zeros_like(q)
        # (pages, page, heads, dim) -> (pages, heads, page, dim).
        k = k_cache.permute(0, 2, 1, 3)
        v = v_cache.permute(0, 2, 1, 3)
        table, cu_k, max_k, _width = _block_table(
            indptr, indices, last_lens, page_size, int(max_seqlen_kv)
        )
    else:
        raise NotImplementedError(
            "ixinfer paged FMHA supports page sizes "
            f"{list(_NATIVE_PAGES)}; page_size=1 is packed into {_PACK_PAGE}. "
            f"Got page_size={page_size}."
        )
    max_q = int(max_seqlen_q)
    max_k = max(int(max_seqlen_kv), max_k)
    if q.shape[0] == 0 or max_q == 0 or max_k == 0:
        return torch.zeros_like(q)
    out = torch.empty_like(q)

    lse = torch.empty(q.shape[1], q.shape[0], dtype=torch.float32, device=q.device)
    err = ctypes.create_string_buffer(512)
    q_shape, q_stride = _ivec(_shape(q)), _svec(_stride(q))
    k_shape, k_stride = _ivec(_shape(k)), _svec(_stride(k))
    v_shape, v_stride = _ivec(_shape(v)), _svec(_stride(v))
    o_shape, o_stride = _ivec(_shape(out)), _svec(_stride(out))
    t_shape, t_stride = _ivec(_shape(table)), _svec(_stride(table))
    l_shape, l_stride = _ivec(_shape(lse)), _svec(_stride(lse))
    status = _load().phyai_iluvatar_fmha_paged(
        q.data_ptr(),
        q_shape,
        q_stride,
        k.data_ptr(),
        k_shape,
        k_stride,
        v.data_ptr(),
        v_shape,
        v_stride,
        out.data_ptr(),
        o_shape,
        o_stride,
        cu_q.data_ptr(),
        cu_q.numel(),
        cu_k.data_ptr(),
        cu_k.numel(),
        table.data_ptr(),
        t_shape,
        t_stride,
        lse.data_ptr(),
        l_shape,
        l_stride,
        _HALF[q.dtype],
        cu_q.numel() - 1,
        max_q,
        max_k,
        int(bool(causal)),
        float(softmax_scale),
        torch.cuda.current_stream(q.device).cuda_stream,
        err,
        len(err),
    )
    if status != 0:
        detail = err.value.decode() or f"status {status}"
        raise RuntimeError(f"iluvatar FMHA failed: {detail}")
    return out


def _window_bounds(sliding_window: int | None, *, causal: bool) -> tuple[int, int]:
    if sliding_window is None:
        return -1, -1
    if sliding_window <= 0:
        raise ValueError(f"sliding_window must be positive, got {sliding_window}")
    if not causal:
        raise ValueError("ixinfer FMHA sliding_window requires causal=True")
    return int(sliding_window) - 1, 0


def batch_prefill_ragged(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    softmax_scale: float,
    causal: bool,
    *,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
) -> torch.Tensor:
    """Run cacheless ragged (varlen) FMHA via ``cuinferFmhaFwdFunc``.

    ``q`` is ``(total_q, heads, dim)`` and ``k``/``v`` are
    ``(total_kv, kv_heads, dim)``. ``max_seqlen_q`` and ``max_seqlen_kv``
    are host upper bounds (``q.shape[0]`` and ``k.shape[0]`` work without a
    device-to-host sync), keeping the call CUDA-graph capture safe.
    """
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(
            "q, k, v must be 3-D (tokens, heads, dim), got "
            f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if q.dtype not in _HALF:
        raise ValueError(f"ixinfer FMHA supports fp16 and bf16, got {q.dtype}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("k and v must match q's dtype")
    if q.shape[-1] % 2 or k.shape[-1] != q.shape[-1] or v.shape[-1] != q.shape[-1]:
        raise ValueError("ixinfer FMHA requires matching even head dims")

    win_left, win_right = _window_bounds(sliding_window, causal=bool(causal))
    softcap = 0.0 if logits_soft_cap is None else float(logits_soft_cap)
    max_q = int(max_seqlen_q)
    max_k = int(max_seqlen_kv)
    if q.shape[0] == 0 or max_q == 0 or max_k == 0 or k.shape[0] == 0:
        return torch.zeros_like(q)

    cu_q = _as_int32(cu_seqlens_q.to(device=q.device))
    cu_k = _as_int32(cu_seqlens_kv.to(device=q.device))
    out = torch.empty_like(q)
    err = ctypes.create_string_buffer(512)
    q_shape, q_stride = _ivec(_shape(q)), _svec(_stride(q))
    k_shape, k_stride = _ivec(_shape(k)), _svec(_stride(k))
    v_shape, v_stride = _ivec(_shape(v)), _svec(_stride(v))
    o_shape, o_stride = _ivec(_shape(out)), _svec(_stride(out))
    status = _load().phyai_iluvatar_fmha_ragged(
        q.data_ptr(),
        q_shape,
        q_stride,
        k.data_ptr(),
        k_shape,
        k_stride,
        v.data_ptr(),
        v_shape,
        v_stride,
        out.data_ptr(),
        o_shape,
        o_stride,
        cu_q.data_ptr(),
        cu_q.numel(),
        cu_k.data_ptr(),
        cu_k.numel(),
        _HALF[q.dtype],
        cu_q.numel() - 1,
        max_q,
        max_k,
        int(bool(causal)),
        float(softmax_scale),
        win_left,
        win_right,
        softcap,
        torch.cuda.current_stream(q.device).cuda_stream,
        err,
        len(err),
    )
    if status != 0:
        detail = err.value.decode() or f"status {status}"
        raise RuntimeError(f"iluvatar ragged FMHA failed: {detail}")
    return out


def batch_prefill_padded(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    *,
    mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
) -> torch.Tensor:
    """Run cacheless padded 4-D FMHA via ``cuinferFmhaFwdFp16UnpadEQLenFuncV2``.

    ``q`` is ``(B, S_q, H, D)`` and ``k``/``v`` are ``(B, S_kv, H_kv, D)``.
    ``mask`` (optional) is a 4-D tensor broadcastable to ``(B, H, S_q, S_kv)``:
    ``bool`` (True = attend, False = masked out) or additive logit bias in
    ``float32`` / ``q.dtype``. When ``mask`` is given, ``causal`` and
    ``sliding_window`` must already be folded into it.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            "q, k, v must be 4-D (B, S, H, D), got "
            f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if q.dtype not in _HALF:
        raise ValueError(f"ixinfer FMHA supports fp16 and bf16, got {q.dtype}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("k and v must match q's dtype")
    head_dim = int(q.shape[-1])
    if head_dim % 2 or k.shape[-1] != head_dim or v.shape[-1] != head_dim:
        raise ValueError("ixinfer FMHA requires matching even head dims")
    if q.shape[0] == 0 or q.shape[1] == 0 or k.shape[1] == 0:
        return torch.zeros_like(q)

    softcap = 0.0 if logits_soft_cap is None else float(logits_soft_cap)
    pad_tail = 0
    if mask is not None:
        if causal or sliding_window is not None:
            raise ValueError(
                "ixinfer padded FMHA requires causal and sliding_window to be "
                "folded into mask when mask is provided"
            )
        if mask.ndim != 4:
            raise ValueError(f"mask must be 4-D, got shape {tuple(mask.shape)}")
        if mask.dtype not in (torch.bool, torch.float32, q.dtype):
            raise ValueError(
                f"ixinfer padded FMHA mask dtype must be bool, float32, or "
                f"{q.dtype}, got {mask.dtype}"
            )
        mask = mask.to(device=q.device).contiguous()
        if head_dim not in _MASKED_PADDED_HEAD_DIMS:
            padded_dim = next(
                (d for d in _MASKED_PADDED_HEAD_DIMS if d >= head_dim), None
            )
            if padded_dim is None:
                raise ValueError(
                    f"ixinfer masked padded FMHA does not support head_dim={head_dim}"
                )
            pad_tail = padded_dim - head_dim
            q = F.pad(q, (0, pad_tail))
            k = F.pad(k, (0, pad_tail))
            v = F.pad(v, (0, pad_tail))
        win_left, win_right = -1, -1
        mask_ptr = mask.data_ptr()
        mask_shape = _ivec(_shape(mask))
        mask_stride = _svec(_stride(mask))
        mask_dtype = _MASK_DTYPES[mask.dtype]
    else:
        win_left, win_right = _window_bounds(sliding_window, causal=bool(causal))
        mask_ptr = None
        mask_shape = None
        mask_stride = None
        mask_dtype = _MASK_DTYPES[torch.bool]

    out = torch.empty_like(q)
    lse = torch.empty(
        q.shape[0], q.shape[2], q.shape[1], dtype=torch.float32, device=q.device
    )
    err = ctypes.create_string_buffer(512)
    q_shape, q_stride = _ivec(_shape(q)), _svec(_stride(q))
    k_shape, k_stride = _ivec(_shape(k)), _svec(_stride(k))
    v_shape, v_stride = _ivec(_shape(v)), _svec(_stride(v))
    o_shape, o_stride = _ivec(_shape(out)), _svec(_stride(out))
    l_shape, l_stride = _ivec(_shape(lse)), _svec(_stride(lse))
    status = _load().phyai_iluvatar_fmha_padded(
        q.data_ptr(),
        q_shape,
        q_stride,
        k.data_ptr(),
        k_shape,
        k_stride,
        v.data_ptr(),
        v_shape,
        v_stride,
        mask_ptr,
        mask_shape,
        mask_stride,
        mask_dtype,
        out.data_ptr(),
        o_shape,
        o_stride,
        lse.data_ptr(),
        l_shape,
        l_stride,
        _HALF[q.dtype],
        int(bool(causal)),
        float(softmax_scale),
        win_left,
        win_right,
        softcap,
        torch.cuda.current_stream(q.device).cuda_stream,
        err,
        len(err),
    )
    if status != 0:
        detail = err.value.decode() or f"status {status}"
        raise RuntimeError(f"iluvatar padded FMHA failed: {detail}")
    if pad_tail:
        return out[..., :head_dim].contiguous()
    return out


__all__ = [
    "PagePackState",
    "batch_prefill_padded",
    "batch_prefill_paged",
    "batch_prefill_ragged",
    "write_kv_unit",
]
