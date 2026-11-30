"""Policy and stream checks shared by the opt-in Pi0.5 kernels on Thor."""

from weakref import WeakKeyDictionary

import torch

from phyai.kernel.bootstrap import get_kernel_selector

SM110_GEMM = "phyai_kernel.gemm.sm110"

_requested_ids = WeakKeyDictionary()


def policy_requests_sm110(*kernel_ids: str) -> bool:
    selector = get_kernel_selector()
    device = selector.device
    if device is None or device.arch != "sm110" or selector.model.family != "pi05":
        return False
    policy = selector.policy
    cached = _requested_ids.get(selector)
    if cached is None or cached[0] is not policy:
        requested = set()
        for rule in (*policy.rules, *policy.overrides):
            requested.update(rule.prefer)
            if rule.use is not None:
                requested.add(rule.use)
            if rule.restrict_to is not None:
                requested.update(selector.catalog.match_ids(rule.restrict_to))
        cached = (policy, requested)
        _requested_ids[selector] = cached
    return not cached[1].isdisjoint(kernel_ids)


def supports_sm110_stream(device: torch.device | int | None) -> bool:
    from phyai.runtime.cuda_graph_manager import capture_stream_overridden

    if capture_stream_overridden():
        return False
    try:
        from cuda.bindings import driver as cu

        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device)
            status, green_context = cu.cuStreamGetGreenCtx(stream.cuda_stream)
        return status == cu.CUresult.CUDA_SUCCESS and int(green_context) == 0
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        # These schedules use the full device's SM count.
        return False
