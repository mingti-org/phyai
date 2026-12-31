"""Probe device facts used by kernel selection."""

from __future__ import annotations

from functools import lru_cache

import torch

from phyai.device import auto_device, parse_device
from phyai.kernel.types import DeviceProfile
from phyai.utils.vendors import VENDORS, VENDOR_SUGGESTIONS


_VENDOR_BY_TYPE = {
    "npu": "ascend",
    "mlu": "cambricon",
    "xpu": "intel",
    "musa": "mthreads",
}
_TYPE_BY_VENDOR = {vendor: kind for kind, vendor in _VENDOR_BY_TYPE.items()}
_TYPE_BY_VENDOR.update(nvidia="cuda", amd="cuda", iluvatar="cuda", metax="cuda")


def profile_torch_device(profile: DeviceProfile) -> torch.device:
    """Resolve the torch device for a live or synthetic benchmark profile."""
    kind = _TYPE_BY_VENDOR.get(profile.vendor, profile.vendor)
    if kind == "cpu":
        return torch.device("cpu")
    index = profile.index if profile.index is not None else 0
    return parse_device(f"{kind}:{index}")


_ASCEND_ARCH_PREFIXES = (
    ("ascend950dt", "ascend950dt"),
    ("ascend950pr", "ascend950pr"),
    ("ascend950", "ascend950"),
    ("ascend910_95", "ascend950"),
    ("ascend910_93", "ascend910c"),
    ("ascend910b", "ascend910b"),
    ("ascend910", "ascend910"),
    ("ascend310p", "ascend310p"),
    ("ascend310", "ascend310"),
)


def _ascend_arch_from_name(name: str | None) -> str | None:
    """Map an NPU product name to its canonical catalog architecture."""

    if not name:
        return None
    compact = str(name).strip().lower().replace(" ", "").replace("-", "")
    for prefix, arch in _ASCEND_ARCH_PREFIXES:
        if compact.startswith(prefix):
            return arch
    return None


def _probe_ascend_arch(index: int | None) -> str | None:
    """Read the NPU product name when torch_npu is available."""

    try:
        import torch_npu

        name = torch_npu.npu.get_device_name(index)
    except (
        ImportError,
        AttributeError,
        RuntimeError,
        AssertionError,
        TypeError,
        ValueError,
    ):
        return None
    return _ascend_arch_from_name(name)


def _synthetic_profile(value: object) -> DeviceProfile:
    """Parse a canonical ``vendor:arch`` device string without touching CUDA."""

    text = str(value).strip().lower()
    if ":" not in text:
        hint = ""
        for candidate in VENDORS.values():
            if text.startswith(candidate.series):
                hint = f"; did you mean '{candidate.name}:{text}'?"
                break
        raise ValueError(
            f"cannot parse device {value!r}: a synthetic device is written "
            f"'vendor:arch', e.g. 'nvidia:sm90'{hint}"
        )

    vendor_name, arch = text.split(":", 1)
    vendor = VENDORS.get(vendor_name)
    if vendor is None:
        suggestion = VENDOR_SUGGESTIONS.get(vendor_name)
        hint = f"; write '{suggestion}:{arch}'" if suggestion else ""
        raise ValueError(
            f"unknown device vendor {vendor_name!r} "
            f"(known: {', '.join(sorted(VENDORS))}){hint}"
        )
    known = vendor.products.get(arch)
    if known is not None:
        raise ValueError(
            f"{arch!r} is a product name, not an architecture; write "
            f"{known!r} instead (as in {vendor.name}:{known})"
        )
    if not arch.startswith(vendor.series):
        raise ValueError(
            f"{arch!r} does not look like a {vendor.name} architecture; "
            f"{vendor.name} architecture names start with {vendor.series!r} "
            f"(e.g. '{vendor.name}:{vendor.example_arch}')"
        )
    return DeviceProfile(vendor=vendor.name, arch=arch)


@lru_cache(maxsize=16)
def _probe_device_cached(device_key: str) -> DeviceProfile:
    """Return a canonical profile for ``device`` without compiling kernels."""

    target = torch.device(device_key)
    vendor = _VENDOR_BY_TYPE.get(target.type, target.type)
    arch: str | None = None
    index: int | None = target.index

    if target.type == "cuda":
        # ROCm, CoreX, and MetaX all use the CUDA device API. CoreX sets
        # gcnArchName to "Iluvatar <product>" and a compute capability that
        # is not an NVIDIA SM version, so the name decides the vendor.
        vendor, arch = _classify_cuda_device(index)
    elif target.type == "npu":
        arch = _probe_ascend_arch(index)
    return DeviceProfile(vendor=vendor, arch=arch, index=index)


def _classify_cuda_device(index: int | None) -> tuple[str, str | None]:
    """Return the vendor and architecture of one ``cuda`` device."""

    try:
        props = torch.cuda.get_device_properties(index)
    except (RuntimeError, AssertionError):
        props = None
    gcn_name = str(getattr(props, "gcnArchName", "") or "") if props is not None else ""
    if gcn_name.startswith("Iluvatar"):
        arch = gcn_name.strip().lower().replace(" ", "-") or None
        return "iluvatar", arch

    # PyTorch exposes ROCm devices through the CUDA device API.
    if getattr(torch.version, "hip", None):
        if props is None:
            return "amd", None
        arch = (
            str(getattr(props, "gcnArchName", "") or "").lower().split(":", 1)[0]
            or None
        )
        return "amd", arch

    # mcPyTorch uses the CUDA API and reports CUDA-compatible SM numbers.
    # The device name identifies the actual vendor.
    name = str(getattr(props, "name", "") or "").strip().lower()
    if name.startswith(("metax", "mxc")):
        return "metax", None

    try:
        major, minor = torch.cuda.get_device_capability(index)
    except (RuntimeError, AssertionError):
        return "nvidia", None
    return "nvidia", f"sm{major}{minor}"


def probe_device(
    device: DeviceProfile | torch.device | str | None = None,
) -> DeviceProfile:
    """Return a canonical profile for a device or ``vendor:arch`` string."""

    if isinstance(device, DeviceProfile):
        return device
    if device is None:
        device = auto_device()
    try:
        target = parse_device(device)
    except (AssertionError, RuntimeError, TypeError, ValueError):
        return _synthetic_profile(device)
    if target.index is None and target.type not in {"cpu", "meta"}:
        # Cache properties by concrete index. A worker can change its current card.
        try:
            index = torch.get_device_module(target).current_device()
            target = torch.device(target.type, index)
        except (AttributeError, AssertionError, RuntimeError, TypeError, ValueError):
            pass
    return _probe_device_cached(str(target))


__all__ = ["probe_device", "profile_torch_device"]
