"""CoreX toolkit discovery and captured K-padded weight updates."""

import ctypes
from types import SimpleNamespace

import pytest
import torch

from phyai.kernel.device import probe_device


@pytest.mark.parametrize("library_dir", ["runtime", "lib64", "lib", None])
def test_corex_library_search_order(monkeypatch, tmp_path, library_dir):
    from phyai_kernel.iluvatar import attention
    from phyai_kernel.iluvatar.availability import available

    props = SimpleNamespace(gcnArchName="other")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    monkeypatch.setenv("COREX_PATH", str(tmp_path))
    monkeypatch.setenv("LD_LIBRARY_PATH", str(tmp_path / "runtime"))
    attempts = []
    soname = "libcuinfer.so"
    target = str(tmp_path / library_dir / soname) if library_dir else soname

    def load(path):
        attempts.append(path)
        if path != target:
            raise OSError(path)

    monkeypatch.setattr(ctypes, "CDLL", load)
    assert not available()
    assert not attempts
    props.gcnArchName = "Iluvatar"
    assert available()
    paths = [str(tmp_path / p / soname) for p in ("runtime", "lib64", "lib")] + [soname]
    assert attempts == paths[: paths.index(target) + 1]
    command = []
    monkeypatch.setattr(attention.subprocess, "check_call", command.extend)
    attention._compile_fmha(
        tmp_path / "test.cpp", tmp_path / "out.so", corex=str(tmp_path)
    )
    assert (target if library_dir else "-lcuinfer") in command


@pytest.mark.skipif(
    not torch.cuda.is_available() or probe_device().vendor != "iluvatar",
    reason="requires an Iluvatar CoreX GPU",
)
@pytest.mark.parametrize("inference_weight", [False, True])
def test_warm_kpad_graph_weight_updates(inference_weight):
    from phyai_kernel.iluvatar import gemm

    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        with torch.inference_mode(inference_weight):
            layer = torch.nn.Linear(
                272, 32, bias=False, device="cuda", dtype=torch.bfloat16
            )
        x = torch.ones(8, 272, device="cuda", dtype=layer.weight.dtype)
        layer.weight.fill_(1)
        gemm.linear_kpad32(layer, x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = gemm.linear_kpad32(layer, x)
        graph.replay()
        torch.testing.assert_close(out, torch.full_like(out, 272))
        layer.weight.fill_(2)
        if inference_weight:
            assert layer not in gemm._KPAD_CACHE
        else:
            padded = gemm._KPAD_CACHE[layer][-1]
            gemm.refresh_kpad_weights(layer)
            assert gemm._KPAD_CACHE[layer][-1] is padded
        graph.replay()
        torch.testing.assert_close(out, torch.full_like(out, 544))
        graph.reset()
