"""Explicit, source-keyed extension builds for the qualified Orin toolchain."""

from dataclasses import dataclass
from pathlib import Path
from contextlib import contextmanager
import functools, hashlib, importlib.metadata, json, os, sys, threading

ROOT = Path(__file__).resolve().parent
LOCK = threading.RLock()
BF16 = "-U__CUDA_NO_BFLOAT16_CONVERSIONS__"
COMMON = ["-O3", "--expt-relaxed-constexpr", BF16]
SPECS = {
    "weight_quant": ("producers", ["weight_quant.cu"], ["-O3", BF16], False),
    "producer": (
        "producers",
        ["binding.cpp", "fusion.cu"],
        ["-O3", "--use_fast_math"],
        False,
    ),
    "gemm": (
        "gemm",
        [
            "binding.cpp",
            "dispatch.cu",
            "splitk.cu",
            *[f"tile_{i}.cu" for i in range(10)],
        ],
        COMMON,
        True,
    ),
    "paired": (
        "base/fusion",
        ["paired_binding.cpp", "paired_kernel.cu"],
        COMMON + ["--use_fast_math", "-Xcompiler=-fvisibility=hidden", "-Xptxas=-v"],
        True,
    ),
    "bf16": (
        "base/bf16",
        ["bf16_binding.cpp", "bf16_kernel.cu"],
        COMMON + ["--ftz=false", "-Xcompiler=-fvisibility=hidden", "-Xptxas=-v"],
        True,
    ),
    "vision": (
        "vision/native",
        ["binding.cpp", *[f"tile_{i}.cu" for i in range(4)]],
        COMMON + ["--ftz=false", "--fmad=false", "-Xcompiler=-fvisibility=hidden"],
        True,
    ),
    "vision_longk": (
        "vision/native_longk",
        ["binding.cpp", *[f"tile_{i}.cu" for i in range(3)]],
        COMMON + ["--ftz=false", "--fmad=false", "-Xcompiler=-fvisibility=hidden"],
        True,
    ),
    "scaled_quant": (
        "vision/scaled_quant",
        ["scaled_quant.cu"],
        [
            "-O3",
            "-std=c++17",
            "--ftz=false",
            "--fmad=false",
            BF16,
            "-Xcompiler=-fvisibility=hidden",
        ],
        False,
    ),
    "gelu_quant": (
        "vision_fusion/gelu_quant",
        ["gelu_quant.cu"],
        [
            "-O3",
            "-std=c++17",
            "--ftz=false",
            "--prec-div=true",
            "--prec-sqrt=true",
            "--fmad=true",
            BF16,
            "-Xcompiler=-fvisibility=hidden",
        ],
        False,
    ),
    "rope_kv": (
        "dataflow/rope_kv",
        ["rope_kv.cu"],
        [
            "-O3",
            "-std=c++17",
            "--use_fast_math",
            "-DFLASHINFER_ENABLE_BF16",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            BF16,
            "-Xcompiler=-fvisibility=hidden",
        ],
        False,
    ),
    "expert_gemm": (
        "expert_gemm/native",
        ["binding.cpp", "dispatch.cu", *[f"tile_{i}.cu" for i in range(8)]],
        COMMON + ["-lineinfo", "--ftz=false", "--fmad=false", "--ptxas-options=-v"],
        True,
    ),
}


@dataclass(frozen=True)
class BuildOptions:
    cutlass_include: Path | None = None
    cache_dir: Path = Path.home() / ".cache" / "phyai" / "orin_int8"
    build_jobs: int = 1


_OPTIONS = BuildOptions()


def configure(*, cutlass_include, cache_dir=None, build_jobs=1):
    """Choose build paths explicitly, before loading any native library."""
    global _OPTIONS
    if isinstance(build_jobs, bool) or build_jobs not in (1, 2):
        raise ValueError("build_jobs must be 1 or 2 on Orin")
    options = BuildOptions(
        cutlass_include=Path(cutlass_include).expanduser().resolve()
        if cutlass_include is not None
        else None,
        cache_dir=Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else BuildOptions().cache_dir,
        build_jobs=build_jobs,
    )
    with LOCK:
        if extension.cache_info().currsize and options != _OPTIONS:
            raise RuntimeError(
                "Build options cannot change after loading a native library"
            )
        _OPTIONS = options
    return options


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _cutlass():
    if _OPTIONS.cutlass_include is None:
        raise RuntimeError(
            "Call configure(cutlass_include=...) with the CUTLASS 4.4.2 include directory before prepare()"
        )
    path = _OPTIONS.cutlass_include
    if not (path / "cutlass/cutlass.h").is_file():
        raise FileNotFoundError(path / "cutlass/cutlass.h")
    return path


def _flashinfer():
    import flashinfer

    path = Path(flashinfer.__file__).resolve().parent / "data/include"
    if not (path / "flashinfer/pos_enc.cuh").is_file():
        raise FileNotFoundError(path / "flashinfer/pos_enc.cuh")
    return path


@contextmanager
def _build_environment():
    settings = {
        "TORCH_CUDA_ARCH_LIST": "8.7",
        "MAX_JOBS": str(_OPTIONS.build_jobs),
    }
    old = {key: os.environ.get(key) for key in settings}
    try:
        os.environ.update(settings)
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@functools.lru_cache(maxsize=None)
def extension(key):
    import torch
    from torch.utils.cpp_extension import load

    if key not in SPECS:
        raise KeyError(key)
    if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Call prepare() before CUDA Graph capture")
    folder, names, flags, cutlass = SPECS[key]
    source = ROOT / folder
    includes = []
    deps = {}
    if cutlass:
        path = _cutlass()
        includes.append(str(path))
        for name in [
            "cutlass/version.h",
            "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h",
        ]:
            deps[name] = _sha(path / name)
    if key == "rope_kv":
        path = _flashinfer()
        includes += [
            str(path),
            str(path.parent / "cccl/libcudacxx/include"),
            str(path.parent / "cccl/cub"),
            str(path.parent / "cccl/thrust"),
        ]
        deps["flashinfer/pos_enc.cuh"] = _sha(path / "flashinfer/pos_enc.cuh")
    identity = dict(
        key=key,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        python=sys.version,
        abi=torch._C._GLIBCXX_USE_CXX11_ABI,
        flags=flags,
        source={
            p.name: _sha(p)
            for p in sorted(source.iterdir())
            if p.suffix in (".cu", ".cpp", ".cuh", ".h", ".def")
        },
        dependencies=deps,
    )
    token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    name = f"phyai_orin_{key}_{token}"
    cache = _OPTIONS.cache_dir / name
    with LOCK, _build_environment():
        cache.mkdir(parents=True, exist_ok=True)
        module = load(
            name=name,
            sources=[str(source / n) for n in names],
            extra_include_paths=includes,
            extra_cflags=["-O2", "-std=c++17"],
            extra_cuda_cflags=flags,
            build_directory=str(cache),
            verbose=True,
        )
        (cache / "build_identity.json").write_text(
            json.dumps(identity, indent=2) + "\n", encoding="utf-8"
        )
    return module


def prepare():
    return {key: extension(key).__file__ for key in SPECS}
