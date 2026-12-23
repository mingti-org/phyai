"""Explicit PI0.5 Orin backend. Importing this package does not import torch or build."""

__all__ = ["install", "prepare", "configure"]


def install(engine, warmup_requests, *, vision_mlp_int8=True):
    from .runtime import install as _install

    return _install(engine, warmup_requests, vision_mlp_int8=vision_mlp_int8)


def prepare():
    from ._build import prepare as _prepare

    return _prepare()


def configure(*, cutlass_include, cache_dir=None, build_jobs=1):
    from ._build import configure as _configure

    return _configure(
        cutlass_include=cutlass_include, cache_dir=cache_dir, build_jobs=build_jobs
    )
