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
import stat
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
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
_fallback_cache_dir: Path | None = None
_private_cache: tempfile.TemporaryDirectory | None = None
_cache_dir_lock = threading.Lock()


def launch_on_device(device, kernel, *args) -> int:
    """A CoreX stream must belong to the current device at launch."""
    import torch

    with torch.cuda.device(device):
        return kernel(*args, torch.cuda.current_stream(device).cuda_stream)


def corex_root() -> str:
    """Return the CoreX toolkit root directory."""
    return os.environ.get("COREX_PATH", "/usr/local/corex")


def _primary_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "phyai" / "iluvatar"


def _is_writable_dir(path: Path) -> bool:
    try:
        with tempfile.NamedTemporaryFile(dir=path, prefix=".phyai_probe_"):
            return True
    except OSError:
        return False


def _is_trusted_dir(path: Path, *, allow_root: bool = False) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    uid = os.getuid()
    owner_ok = st.st_uid == uid or (allow_root and st.st_uid == 0)
    return stat.S_ISDIR(st.st_mode) and owner_ok and (st.st_mode & 0o022) == 0


def _is_trusted_ancestor(path: Path) -> bool:
    try:
        st = os.stat(path)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        return False
    uid = os.getuid()
    if st.st_uid in (uid, 0) and (st.st_mode & 0o022) == 0:
        return True
    # Sticky root-owned directories such as /tmp prevent other users from
    # renaming or replacing our subdirectory inside them.
    return st.st_uid == 0 and (st.st_mode & stat.S_ISVTX) != 0


def _canonical_trusted_ancestors(base: Path) -> Path | None:
    """Verify lexical and resolved ancestors of ``base`` and return its canonical path."""
    # Reject symlinks sitting inside untrusted lexical parents before resolving.
    cur = base if base.is_absolute() else Path.cwd() / base
    for anc in (cur, *cur.parents):
        try:
            st = os.lstat(anc)
        except OSError:
            return None
        if stat.S_ISLNK(st.st_mode):
            if not _is_trusted_ancestor(anc.parent):
                return None
        elif not _is_trusted_ancestor(anc):
            return None
    try:
        resolved = cur.resolve(strict=True)
    except OSError:
        return None
    for anc in (resolved, *resolved.parents):
        if not _is_trusted_ancestor(anc):
            return None
    return resolved


def _resolve_trusted_cache_dir(
    cache_dir: Path, *, allow_root: bool = False
) -> Path | None:
    if not _is_trusted_dir(cache_dir, allow_root=allow_root):
        return None
    if not _is_trusted_dir(cache_dir.parent, allow_root=True):
        return None
    resolved_base = _canonical_trusted_ancestors(cache_dir.parent.parent)
    if resolved_base is None:
        return None
    canonical = resolved_base / cache_dir.parent.name / cache_dir.name
    if not _is_trusted_dir(canonical, allow_root=allow_root):
        return None
    return canonical


def _is_trusted_cache_dir(cache_dir: Path, *, allow_root: bool = False) -> bool:
    return _resolve_trusted_cache_dir(cache_dir, allow_root=allow_root) is not None


def _resolve_trusted_leaf_dir(path: Path) -> Path | None:
    if not _is_trusted_dir(path, allow_root=False):
        return None
    resolved_parent = _canonical_trusted_ancestors(path.parent)
    if resolved_parent is None:
        return None
    canonical = resolved_parent / path.name
    if not _is_trusted_dir(canonical, allow_root=False):
        return None
    return canonical


def is_trusted_binary(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return (
        stat.S_ISREG(st.st_mode)
        and st.st_uid in (os.getuid(), 0)
        and (st.st_mode & 0o022) == 0
    )


def _is_safe_owned_dir(path: Path) -> bool:
    return _resolve_trusted_leaf_dir(path) is not None


def _mkdir_private(path: Path) -> None:
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        return
    os.chmod(path, 0o700)


def find_cached_binary(filename: str) -> Path | None:
    """Return an existing pre-built binary from a trusted primary cache if present."""
    cache_dir = _resolve_trusted_cache_dir(_primary_cache_dir(), allow_root=True)
    if cache_dir is None:
        return None
    candidate = cache_dir / filename
    if is_trusted_binary(candidate):
        return candidate
    return None


def jit_cache_dir() -> Path:
    """Return a writable, trusted, owner-private directory for JIT-compiled shared objects."""
    global _fallback_cache_dir, _private_cache
    candidate = _primary_cache_dir()
    try:
        base = candidate.parent.parent
        base.mkdir(parents=True, exist_ok=True)
        _mkdir_private(candidate.parent)
        _mkdir_private(candidate)
        trusted = _resolve_trusted_cache_dir(candidate, allow_root=False)
        if trusted is not None and _is_writable_dir(trusted):
            return trusted
    except OSError:
        pass

    with _cache_dir_lock:
        if _fallback_cache_dir is not None:
            trusted = _resolve_trusted_leaf_dir(_fallback_cache_dir)
            if trusted is not None and _is_writable_dir(trusted):
                return trusted
        tmp_roots: list[Path] = []
        for raw_root in (Path(tempfile.gettempdir()), Path("/tmp")):
            canonical_root = _canonical_trusted_ancestors(raw_root)
            if canonical_root is not None and canonical_root not in tmp_roots:
                tmp_roots.append(canonical_root)
        for root in tmp_roots:
            shared_tmp = root / f"phyai-iluvatar-{os.getuid()}"
            try:
                _mkdir_private(shared_tmp)
            except OSError:
                shared_tmp = None
            if shared_tmp is not None:
                trusted = _resolve_trusted_leaf_dir(shared_tmp)
                if trusted is not None and _is_writable_dir(trusted):
                    _fallback_cache_dir = trusted
                    return trusted
            try:
                owner = tempfile.TemporaryDirectory(
                    prefix=f"phyai-iluvatar-{os.getuid()}-", dir=str(root)
                )
                private_dir = Path(owner.name)
                os.chmod(private_dir, 0o700)
                trusted = _resolve_trusted_leaf_dir(private_dir)
                if trusted is not None and _is_writable_dir(trusted):
                    _private_cache = owner
                    _fallback_cache_dir = trusted
                    return trusted
                owner.cleanup()
            except OSError:
                continue
        raise PermissionError(
            "No trusted writable directory available for Iluvatar JIT kernel cache."
        )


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


def load_jit_library(
    filename: str,
    build: Callable[[Path], None],
    bind: Callable[[ctypes.CDLL], None],
) -> ctypes.CDLL:
    """Load a trusted library or publish a build only after binding its exports."""

    def load_bound(path: Path) -> ctypes.CDLL:
        lib = ctypes.CDLL(str(path))
        bind(lib)
        return lib

    def try_cached(path: Path) -> ctypes.CDLL | None:
        try:
            return load_bound(path)
        except (OSError, AttributeError):
            return None

    prebuilt = find_cached_binary(filename)
    if prebuilt is not None:
        lib = try_cached(prebuilt)
        if lib is not None:
            return lib

    binary = jit_cache_dir() / filename
    with open(binary.with_suffix(".so.lock"), "a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        # A peer may have built the library while we waited, including in a
        # fallback directory when the primary cache is read-only.
        if prebuilt is None and is_trusted_binary(binary):
            prebuilt = binary
            lib = try_cached(prebuilt)
            if lib is not None:
                return lib
        if prebuilt is not None:
            # Never overwrite an incompatible prebuilt, even in a writable cache.
            binary = binary.with_suffix(".rebuilt.so")
            if is_trusted_binary(binary):
                lib = try_cached(binary)
                if lib is not None:
                    return lib

        # dlopen can retain a handle after a failed bind. Use a fresh pathname
        # on every attempt and return the validated handle without reopening it.
        with tempfile.NamedTemporaryFile(
            dir=binary.parent, prefix=f"{binary.name}.", suffix=".tmp", delete=False
        ) as tmp_file:
            tmp = Path(tmp_file.name)
        try:
            build(tmp)
            tmp.chmod(0o755)
            lib = load_bound(tmp)
            os.replace(tmp, binary)
            return lib
        finally:
            tmp.unlink(missing_ok=True)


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
    lib.phyai_iluvatar_rope.argtypes = [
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
        ctypes.c_int,  # input_rows
        ctypes.c_int,  # output_rows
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
        ctypes.c_void_p,  # pos_next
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
        ctypes.c_void_p,  # block_offsets
        ctypes.c_void_p,  # table
        ctypes.c_void_p,  # slot_to_pos
        ctypes.c_void_p,  # pos_next
        ctypes.c_int,  # batch
        ctypes.c_int,  # max_blocks
        ctypes.c_int,  # max_tokens
        ctypes.c_int,  # cap_blocks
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
        ctypes.c_void_p,  # pos_next
        ctypes.c_void_p,  # slot_seen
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
        _lib = load_jit_library(
            f"_iluvatar_{tag}.so",
            lambda tmp: _compile(csrc, tmp, corex=corex, arch=arch),
            _bind,
        )
        return _lib
