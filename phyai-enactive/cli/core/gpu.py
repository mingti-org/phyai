"""GPU detection and accelerate-config auto-pick for the enactive CLI.

This module prefers ``nvidia-smi`` and falls back to the installed PyTorch
runtime. It estimates per-card batch capacity and picks an accelerate topology
matching the detected process count.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from typing import Mapping


# Shared model-side overhead (Qwen3-VL understander + action-flow generator + optimizer/DDP
# buffers, before per-sample activations). Conservative; used when a model
# preset does not provide its own base_vram_overhead_gb.
DEFAULT_BASE_OVERHEAD_GB = 25.0

# Fraction of total VRAM we allow to be used. Leaves head-room for transient
# spikes (gradient checkpointing recompute, autograd buffers, NCCL temp).
DEFAULT_SAFETY = 0.85
GPU_PROFILES = {
    "safe": {
        "safety": 0.78,
        "extra_overhead_gb": 6.0,
        "description": "avoid OOM; recommended for first run or long sequence configs",
    },
    "balanced": {
        "safety": 0.85,
        "extra_overhead_gb": 0.0,
        "description": "default estimate based on recorded Enactive training runs",
    },
    "aggressive": {
        "safety": 0.92,
        "extra_overhead_gb": -2.0,
        "description": "throughput probe; may OOM on activation spikes",
    },
}


@dataclass(frozen=True)
class GpuInfo:
    """One row per detected GPU; we assume homogeneous nodes."""

    name: str
    count: int
    vram_gb: float

    @property
    def family(self) -> str:
        """Coarse family key used for description, e.g. ``h100_80``."""
        lowered = self.name.lower()
        if self.vram_gb >= 94:
            mem = 96
        elif self.vram_gb >= 78:
            mem = 80
        elif self.vram_gb >= 38:
            mem = 40
        elif self.vram_gb >= 22:
            mem = 24
        else:
            mem = int(round(self.vram_gb))
        for needle, key in (
            ("h100", "h100"),
            ("h800", "h800"),
            ("h20", "h20"),
            ("a100", "a100"),
            ("a800", "a800"),
            ("rtx 4090", "rtx4090"),
            ("4090", "rtx4090"),
            ("rtx 3090", "rtx3090"),
            ("3090", "rtx3090"),
            ("v100", "v100"),
            ("l40", "l40"),
        ):
            if needle in lowered:
                return f"{key}_{mem}"
        return f"unknown_{mem}gb"


def detect_gpus() -> GpuInfo | None:
    """Return the first homogeneous GPU group, or ``None`` if undetectable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return _detect_gpus_with_torch()
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[1].isdigit():
            rows.append((parts[0], int(parts[1])))
    if not rows:
        return _detect_gpus_with_torch()
    head_name, head_mem = rows[0]
    homo = [r for r in rows if r[0] == head_name]
    return GpuInfo(name=head_name, count=len(homo), vram_gb=head_mem / 1024.0)


def _detect_gpus_with_torch() -> GpuInfo | None:
    try:
        import torch
    except ImportError:
        return None
    count = int(torch.cuda.device_count())
    if count < 1:
        return None
    properties = [torch.cuda.get_device_properties(index) for index in range(count)]
    head = properties[0]
    homogeneous = [item for item in properties if item.name == head.name]
    if not homogeneous:
        return None
    return GpuInfo(
        name=str(head.name),
        count=len(homogeneous),
        vram_gb=float(head.total_memory) / (1024.0**3),
    )


_ACCEL_GPU_RE = re.compile(r"(?:^|[-_])g(\d+)(?:[-_]|$)", re.IGNORECASE)


def parse_accelerate_name(name: str) -> int | None:
    """Extract the GPU count from an accelerate topology name."""
    gpu_match = _ACCEL_GPU_RE.search(name)
    if not gpu_match:
        return None
    return int(gpu_match.group(1))


def pick_accelerate(
    *,
    gpu: GpuInfo,
    vram_per_sample_gb: float,
    base_overhead_gb: float = DEFAULT_BASE_OVERHEAD_GB,
    accelerate_entries: Mapping[str, Mapping] | None = None,
    safety: float = DEFAULT_SAFETY,
    prefer_backend: str = "ds-zero2",
) -> dict:
    """Pick an accelerate topology for the detected GPU count.

    Returns a dict with::

        {
            "best_batch": int,          # b we *could* fit under headroom
            "preset_name": str | None,  # closest registered preset name
            "headroom_gb": float,       # available VRAM after overhead+safety
            "rationale": str,
        }

    ``best_batch`` is only a capacity estimate. The runtime owns the actual
    local/global batch contract; accelerate presets own only launch topology.
    """
    free_per_card = gpu.vram_gb * safety - base_overhead_gb
    if vram_per_sample_gb <= 0 or free_per_card <= 0:
        return {
            "best_batch": 1,
            "preset_name": None,
            "headroom_gb": free_per_card,
            "rationale": "not enough VRAM headroom for the configured overhead",
        }
    best_batch = max(1, int(free_per_card // vram_per_sample_gb))

    if accelerate_entries is None:
        return {
            "best_batch": best_batch,
            "preset_name": None,
            "headroom_gb": free_per_card,
            "rationale": "no accelerate presets available to match against",
        }

    candidates: list[str] = []
    for name in accelerate_entries:
        g = parse_accelerate_name(name)
        if g != gpu.count:
            continue
        if prefer_backend and prefer_backend not in name:
            continue
        candidates.append(name)
    if not candidates:
        for name in accelerate_entries:
            g = parse_accelerate_name(name)
            if g == gpu.count:
                candidates.append(name)

    if not candidates:
        return {
            "best_batch": best_batch,
            "preset_name": None,
            "headroom_gb": free_per_card,
            "rationale": f"no registered topology for g{gpu.count}",
        }
    candidates.sort(key=lambda name: ("offload" in name, name))
    preset_name = candidates[0]
    return {
        "best_batch": best_batch,
        "preset_name": preset_name,
        "headroom_gb": free_per_card,
        "rationale": (
            f"{gpu.count}×{gpu.vram_gb:.0f}GB → {free_per_card:.0f}GB/card after "
            f"safety {safety:.0%} and overhead {base_overhead_gb:.0f}GB; "
            f"estimated local batch capacity b≤{best_batch}; picked topology {preset_name}"
        ),
    }


def pick_accelerate_for_profile(
    *,
    gpu: GpuInfo,
    vram_per_sample_gb: float,
    base_overhead_gb: float = DEFAULT_BASE_OVERHEAD_GB,
    accelerate_entries: Mapping[str, Mapping] | None = None,
    profile: str = "balanced",
    prefer_backend: str = "ds-zero2",
) -> dict:
    """Profile wrapper around :func:`pick_accelerate`.

    ``safe`` reserves more transient headroom, ``balanced`` preserves the
    default estimate, and ``aggressive`` reports a larger capacity estimate.
    The profile never changes the runtime batch contract.
    """
    if profile not in GPU_PROFILES:
        raise ValueError(f"unknown GPU profile {profile!r}; expected one of {sorted(GPU_PROFILES)}")
    spec = GPU_PROFILES[profile]
    adjusted_overhead = max(0.0, float(base_overhead_gb) + float(spec["extra_overhead_gb"]))
    result = pick_accelerate(
        gpu=gpu,
        vram_per_sample_gb=vram_per_sample_gb,
        base_overhead_gb=adjusted_overhead,
        accelerate_entries=accelerate_entries,
        safety=float(spec["safety"]),
        prefer_backend=prefer_backend,
    )
    result["profile"] = profile
    result["profile_description"] = spec["description"]
    result["base_overhead_gb"] = base_overhead_gb
    result["adjusted_overhead_gb"] = adjusted_overhead
    return result
