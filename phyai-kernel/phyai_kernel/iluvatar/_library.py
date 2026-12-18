"""Build the Iluvatar CUDA kernels into one shared library.

``gated_activation.cu``, ``t5_gelu.cu``, ``rmsnorm.cu``, ``norm_affine.cu``,
``rope.cu``, ``gdn.cu``, and ``kv_pack.cu`` are compiled together.
``fmha.cpp`` stays a separate library: it links ``libcuinfer``, which the
other kernels do not need.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path

_SOURCES = (
    "gated_activation.cu",
    "t5_gelu.cu",
    "rmsnorm.cu",
    "norm_affine.cu",
    "rope.cu",
    "gdn.cu",
    "kv_pack.cu",
)
_HEADERS = ("vector_io.cuh",)
_lib = None
_lib_lock = threading.Lock()


def corex_root() -> str:
    """Return the CoreX toolkit root directory."""
    return os.environ.get("COREX_PATH", "/usr/local/corex")


def jit_cache_dir() -> Path:
    """Return a writable directory for JIT-compiled Iluvatar shared objects."""
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    candidate = base / "phyai" / "iluvatar"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    except OSError:
        fallback = Path(tempfile.gettempdir()) / f"phyai-iluvatar-{os.getuid()}"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def source_fingerprint(inputs: Sequence[Path], extra: str) -> str:
    """Compute a short content hash covering sources and build parameters."""
    hasher = hashlib.sha256()
    hasher.update(extra.encode("utf-8"))
    for path in inputs:
        hasher.update(b"\0")
        hasher.update(path.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
    return hasher.hexdigest()[:16]


def _compile(csrc: Path, binary: Path, *, corex: str, arch: str) -> None:
    sources = [str(csrc / name) for name in _SOURCES]
    subprocess.check_call(
        [
            f"{corex}/bin/clang++",
            "-x",
            "ivcore",
            f"--cuda-path={corex}",
            f"--offload-arch={arch}",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            f"-I{csrc}",
            *sources,
            "-o",
            str(binary),
            f"-L{corex}/lib64",
            f"-Wl,-rpath,{corex}/lib64",
            "-lcudart",
        ]
    )


def _bind(lib: ctypes.CDLL) -> None:
    lib.phyai_iluvatar_gated_activation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.phyai_iluvatar_gated_activation.restype = ctypes.c_int
    lib.phyai_iluvatar_t5_gelu_contig.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.phyai_iluvatar_t5_gelu_contig.restype = ctypes.c_int
    lib.phyai_iluvatar_t5_gelu_strided.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.phyai_iluvatar_t5_gelu_strided.restype = ctypes.c_int
    lib.phyai_iluvatar_rmsnorm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.phyai_iluvatar_rmsnorm.restype = ctypes.c_int
    lib.phyai_iluvatar_gemma_rmsnorm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.phyai_iluvatar_gemma_rmsnorm.restype = ctypes.c_int
    lib.phyai_iluvatar_rmsnorm_cast_affine.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.phyai_iluvatar_rmsnorm_cast_affine.restype = ctypes.c_int
    lib.phyai_iluvatar_fused_add_rmsnorm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.phyai_iluvatar_fused_add_rmsnorm.restype = ctypes.c_int
    lib.phyai_iluvatar_rmsnorm_silu_mul.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.phyai_iluvatar_rmsnorm_silu_mul.restype = ctypes.c_int
    lib.phyai_iluvatar_layernorm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.phyai_iluvatar_layernorm.restype = ctypes.c_int
    lib.phyai_iluvatar_adarmsnorm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.phyai_iluvatar_adarmsnorm.restype = ctypes.c_int
    lib.phyai_iluvatar_adarmsnorm_gated_residual.argtypes = [
        ctypes.c_void_p,  # residual
        ctypes.c_void_p,  # branch
        ctypes.c_void_p,  # gate_in
        ctypes.c_void_p,  # modulation
        ctypes.c_void_p,  # y
        ctypes.c_void_p,  # residual_out
        ctypes.c_void_p,  # gate_out
        ctypes.c_int,  # rows
        ctypes.c_int,  # n
        ctypes.c_longlong,  # stride_res
        ctypes.c_longlong,  # stride_branch
        ctypes.c_longlong,  # stride_gate_in
        ctypes.c_longlong,  # stride_mod
        ctypes.c_int,  # gate_group_size
        ctypes.c_int,  # mod_group_size
        ctypes.c_float,  # eps
        ctypes.c_int,  # dtype
        ctypes.c_void_p,  # stream
    ]
    lib.phyai_iluvatar_adarmsnorm_gated_residual.restype = ctypes.c_int
    lib.phyai_iluvatar_rope.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.phyai_iluvatar_rope.restype = ctypes.c_int
    lib.phyai_iluvatar_rope_qk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.phyai_iluvatar_rope_qk.restype = ctypes.c_int
    lib.phyai_iluvatar_gdn_recurrent.argtypes = [
        ctypes.c_void_p,  # q
        ctypes.c_void_p,  # k
        ctypes.c_void_p,  # v
        ctypes.c_void_p,  # a
        ctypes.c_void_p,  # b
        ctypes.c_void_p,  # a_log
        ctypes.c_void_p,  # dt_bias
        ctypes.c_void_p,  # state
        ctypes.c_void_p,  # out_state
        ctypes.c_void_p,  # out
        ctypes.c_void_p,  # cu_seqlens
        ctypes.c_void_p,  # state_indices
        ctypes.c_void_p,  # out_state_indices
        ctypes.c_int,  # batch_size
        ctypes.c_int,  # seq_len
        ctypes.c_int,  # num_k_heads
        ctypes.c_int,  # num_v_heads
        ctypes.c_int,  # head_k_dim
        ctypes.c_int,  # head_v_dim
        ctypes.c_float,  # scale
        ctypes.c_int,  # use_qk_l2norm
        ctypes.c_float,  # l2norm_eps
        ctypes.c_int,  # io_dtype
        ctypes.c_int,  # gate_dtype
        ctypes.c_int,  # dt_bias_dtype
        ctypes.c_void_p,  # stream
    ]
    lib.phyai_iluvatar_gdn_recurrent.restype = ctypes.c_int
    lib.phyai_iluvatar_write_kv_unit.argtypes = [
        ctypes.c_void_p,  # k_cache
        ctypes.c_void_p,  # v_cache
        ctypes.c_void_p,  # slot_indices
        ctypes.c_void_p,  # k_in
        ctypes.c_void_p,  # v_in
        ctypes.c_int,  # num_tokens
        ctypes.c_int,  # num_slots
        ctypes.c_int,  # num_kv_heads
        ctypes.c_int,  # head_bytes
        ctypes.c_longlong,  # stride_k_tok_bytes
        ctypes.c_longlong,  # stride_k_head_bytes
        ctypes.c_longlong,  # stride_v_tok_bytes
        ctypes.c_longlong,  # stride_v_head_bytes
        ctypes.c_void_p,  # stream
    ]
    lib.phyai_iluvatar_write_kv_unit.restype = ctypes.c_int
    lib.phyai_iluvatar_write_kv_and_refresh_unit_pages.argtypes = [
        ctypes.c_void_p,  # k_cache
        ctypes.c_void_p,  # v_cache
        ctypes.c_void_p,  # tokens_k
        ctypes.c_void_p,  # tokens_v
        ctypes.c_void_p,  # slot_to_pos
        ctypes.c_void_p,  # slot_indices
        ctypes.c_void_p,  # k_in
        ctypes.c_void_p,  # v_in
        ctypes.c_int,  # num_tokens
        ctypes.c_int,  # num_slots
        ctypes.c_int,  # num_kv_heads
        ctypes.c_int,  # head_bytes
        ctypes.c_longlong,  # stride_k_tok_bytes
        ctypes.c_longlong,  # stride_k_head_bytes
        ctypes.c_longlong,  # stride_v_tok_bytes
        ctypes.c_longlong,  # stride_v_head_bytes
        ctypes.c_void_p,  # stream
    ]
    lib.phyai_iluvatar_write_kv_and_refresh_unit_pages.restype = ctypes.c_int
    lib.phyai_iluvatar_pack_unit_pages.argtypes = [
        ctypes.c_void_p,  # k_cache
        ctypes.c_void_p,  # v_cache
        ctypes.c_void_p,  # kv_indptr
        ctypes.c_void_p,  # kv_indices
        ctypes.c_void_p,  # kv_last_page_lens
        ctypes.c_void_p,  # tokens_k
        ctypes.c_void_p,  # tokens_v
        ctypes.c_void_p,  # cu_k
        ctypes.c_void_p,  # table
        ctypes.c_void_p,  # slot_to_pos
        ctypes.c_int,  # batch
        ctypes.c_int,  # max_blocks
        ctypes.c_int,  # max_tokens
        ctypes.c_int,  # kv_indices_len
        ctypes.c_int,  # num_slots
        ctypes.c_int,  # row_bytes
        ctypes.c_void_p,  # stream
    ]
    lib.phyai_iluvatar_pack_unit_pages.restype = ctypes.c_int
    lib.phyai_iluvatar_refresh_unit_pages.argtypes = [
        ctypes.c_void_p,  # k_cache
        ctypes.c_void_p,  # v_cache
        ctypes.c_void_p,  # tokens_k
        ctypes.c_void_p,  # tokens_v
        ctypes.c_void_p,  # slot_to_pos
        ctypes.c_void_p,  # dirty_slots
        ctypes.c_int,  # num_dirty
        ctypes.c_int,  # num_slots
        ctypes.c_int,  # row_bytes
        ctypes.c_void_p,  # stream
    ]
    lib.phyai_iluvatar_refresh_unit_pages.restype = ctypes.c_int


def load() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    with _lib_lock:
        if _lib is not None:
            return _lib
        here = Path(__file__).resolve().parent
        csrc = here / "csrc"
        corex = corex_root()
        arch = os.environ.get("PHYAI_IVCORE_ARCH", "ivcore11")
        inputs = [csrc / name for name in _SOURCES + _HEADERS]
        tag = source_fingerprint(inputs, f"corex={corex};arch={arch}")
        binary = jit_cache_dir() / f"_iluvatar_{tag}.so"
        if not binary.exists():
            lock_path = binary.with_name(f"{binary.name}.lock")
            with open(lock_path, "w") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                if not binary.exists():
                    tmp = binary.with_name(f"{binary.name}.{os.getpid()}.tmp")
                    try:
                        _compile(csrc, tmp, corex=corex, arch=arch)
                        os.replace(tmp, binary)
                    except BaseException:
                        tmp.unlink(missing_ok=True)
                        raise
        lib = ctypes.CDLL(str(binary))
        _bind(lib)
        _lib = lib
        return lib
