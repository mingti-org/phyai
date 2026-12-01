"""Torch profiling follows the device selected for inference."""

from unittest.mock import Mock

import pytest
import torch

from phyai.device import DeviceBackend
from phyai.utils import profile


def test_gpu_activity_uses_the_selected_backends_profiler(monkeypatch):
    activity = torch.profiler.ProfilerActivity.XPU
    backend = Mock(return_value=DeviceBackend("xpu", profiler_activity=activity))
    monkeypatch.setattr(profile, "get_device_backend", backend)
    collector = Mock()
    monkeypatch.setattr(torch.profiler, "profile", collector)
    profiler = profile.make_profiler(
        profile.ProfilerConfig(backend="torch", device="xpu:2")
    )
    profiler.start()
    backend.assert_called_once_with(torch.device("xpu:2"))
    assert collector.call_args.kwargs["activities"] == [
        torch.profiler.ProfilerActivity.CPU,
        activity,
    ]


def test_cpu_target_uses_cpu_activity_only():
    assert profile._activities_to_torch(profile.ProfilerConfig(device="cpu")) == [
        torch.profiler.ProfilerActivity.CPU
    ]
    with pytest.raises(ValueError, match="requires an accelerator"):
        profile._activities_to_torch(
            profile.ProfilerConfig(activities=("GPU",), device="cpu")
        )
