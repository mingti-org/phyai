"""Lazy Triton kernel API; CPU package discovery never initializes CUDA."""


def launch(*args, **kwargs):
    from .ops import launch as invoke

    return invoke(*args, **kwargs)
