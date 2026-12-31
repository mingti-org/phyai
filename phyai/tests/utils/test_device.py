import os
import subprocess
import sys

import pytest
import torch

from phyai import device as runtime
from phyai.engine_config import EngineConfig
from phyai.kernel.device import probe_device, profile_torch_device


def test_explicit_target_does_not_probe_the_default_accelerator(monkeypatch):
    def unexpected_probe(*args, **kwargs):
        pytest.fail("auto discovery ran despite an explicit target")

    monkeypatch.setattr(torch.accelerator, "current_accelerator", unexpected_probe)
    monkeypatch.setenv("PHYAI_DEVICE", "cpu")
    config = EngineConfig.from_env()
    assert config.device.target == "cpu"
    assert config.device.params_dtype == torch.float32
    assert not config.runtime.use_cuda_graph
    assert runtime.memory_summary("cpu") == (0, 0)


def test_auto_keeps_cpu_for_accelerators_without_worker_binding(monkeypatch):
    monkeypatch.setattr(
        torch.accelerator, "current_accelerator", lambda **_: torch.device("mps")
    )
    assert EngineConfig.auto().device.target == "cpu"


def test_worker_binding_and_kernel_profile_keep_the_selected_index(monkeypatch):
    bound = []
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(torch.xpu, "set_device", bound.append)
    assert runtime.bind_device("xpu") == torch.device("xpu:3")
    assert runtime.bind_device("xpu:1") == torch.device("xpu:1")
    assert bound == [torch.device("xpu:3"), torch.device("xpu:1")]

    for ordinal in (1, 3):
        monkeypatch.setattr(torch.xpu, "current_device", lambda: ordinal)
        profile = probe_device("xpu")
        assert profile.vendor == "intel"
        assert profile_torch_device(profile) == torch.device("xpu", ordinal)


def test_iluvatar_is_identified_by_gcn_arch_name(monkeypatch):
    from phyai.kernel import device as kernel_device

    class Props:
        gcnArchName = "Iluvatar GPU"

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: Props())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (7, 1))
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    kernel_device._probe_device_cached.cache_clear()
    try:
        profile = probe_device("cuda:0")
    finally:
        kernel_device._probe_device_cached.cache_clear()

    assert profile.vendor == "iluvatar"
    assert profile.arch == "iluvatar-gpu"
    assert profile.index == 0
    assert profile_torch_device(profile).type == "cuda"


def test_cuda_without_an_iluvatar_name_stays_nvidia_or_amd(monkeypatch):
    from phyai.kernel import device as kernel_device

    class Nvidia:
        gcnArchName = ""

    class Amd:
        gcnArchName = "gfx942:sramecc+:xnack-"

    kernel_device._probe_device_cached.cache_clear()
    try:
        monkeypatch.setattr(torch.version, "hip", None, raising=False)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: Nvidia())
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (9, 0))
        nvidia = probe_device("cuda:0")

        monkeypatch.setattr(torch.version, "hip", "7.2", raising=False)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: Amd())
        kernel_device._probe_device_cached.cache_clear()
        amd = probe_device("cuda:1")
    finally:
        kernel_device._probe_device_cached.cache_clear()

    assert (nvidia.vendor, nvidia.arch) == ("nvidia", "sm90")
    assert (amd.vendor, amd.arch) == ("amd", "gfx942")


def test_registration_applies_after_eager_only_lookup(monkeypatch):
    monkeypatch.setattr(runtime, "_backends", runtime._backends.copy())
    monkeypatch.delitem(runtime._backends, "xpu", raising=False)
    monkeypatch.setattr(runtime, "_installed_device_backend", runtime.DeviceBackend)
    assert runtime.get_device_backend("xpu").module is torch.xpu
    assert not runtime.supports_graph("xpu:1")
    backend = runtime.DeviceBackend(
        "xpu",
        graph=runtime.GraphBackend(torch.xpu.XPUGraph, torch.xpu.graph),
        profiler_activity=torch.profiler.ProfilerActivity.XPU,
    )
    runtime.register_device_backend(backend)
    assert runtime.get_device_backend("xpu:1") is backend
    assert EngineConfig.auto(target="xpu:1").runtime.use_cuda_graph
    with pytest.raises(ValueError, match="already registered"):
        runtime.register_device_backend(runtime.DeviceBackend("xpu"))


def test_missing_npu_runtime_reports_required_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    monkeypatch.setattr(runtime, "entry_points", lambda **kwargs: ())
    monkeypatch.delitem(runtime._backends, "npu", raising=False)
    with pytest.raises(RuntimeError, match="requires torch_npu"):
        runtime.get_device_backend("npu")
    assert runtime.get_device_backend("cpu").graph is None


def test_builtin_ascend_backend_is_lazy(tmp_path):
    (tmp_path / "torch_npu.py").write_text(
        "import torch, types\n"
        "torch.utils.rename_privateuse1_backend('npu')\n"
        "npu = types.ModuleType('torch.npu')\n"
        "npu.NPUGraph = object\n"
        "npu.graph = object\n"
        "torch._register_device_module('npu', npu)\n"
    )
    script = """
import sys
from phyai.device import get_device_backend, parse_device
from phyai.parallel.dist import default_backend_for_device
assert get_device_backend("cpu").graph is None
assert "torch_npu" not in sys.modules
assert str(parse_device("npu:2")) == "npu:2"
backend = get_device_backend("npu")
assert backend is get_device_backend("npu:1")
assert backend.graph.create is backend.module.NPUGraph
assert backend.graph.capture is backend.module.graph
assert default_backend_for_device("npu:2") == "hccl"
"""
    subprocess.run(
        [sys.executable, "-c", script],
        env={
            **os.environ,
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "PYTHONPATH": os.pathsep.join((str(tmp_path), *sys.path)),
        },
        check=True,
    )


def test_installed_backend_can_define_its_privateuse1_name(tmp_path):
    info = tmp_path / "phyai_test_backend-1.dist-info"
    info.mkdir()
    (info / "entry_points.txt").write_text(
        "[phyai.device_backends]\nphyaitest = phyai_test_backend:backend\n"
    )
    (tmp_path / "phyai_test_backend.py").write_text(
        "import torch\n"
        "from phyai.device import DeviceBackend\n"
        "torch.utils.rename_privateuse1_backend('phyaitest')\n"
        "backend = DeviceBackend('phyaitest', distributed_backend='test_collective')\n"
    )
    # PyTorch allows renaming PrivateUse1 once per process.
    script = """
import sys
from phyai.device import get_device_backend
from phyai.engine_config import EngineConfig

assert get_device_backend("cuda:0").graph is not None
assert "phyai_test_backend" not in sys.modules
assert EngineConfig.auto(target="phyaitest:1").device.target == "phyaitest:1"
backend = get_device_backend("phyaitest:1")
assert backend.distributed_backend == "test_collective"
assert get_device_backend("phyaitest:2") is backend
"""
    subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(tmp_path), *sys.path))},
        check=True,
    )
