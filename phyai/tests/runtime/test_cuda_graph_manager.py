"""Lifecycle and device dispatch for captured graphs."""

import pytest

from phyai.runtime.cuda_graph_manager import CudaGraph


class _FakeTorchGraph:
    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1


def test_cuda_graph_reset_releases_captured_state():
    graph = CudaGraph()
    fake = _FakeTorchGraph()
    graph._graph = fake
    graph._input_buffers = {"input": object()}
    graph._output = object()

    graph.reset()

    assert fake.reset_calls == 1
    assert not graph.is_captured
    assert graph._graph is None
    assert graph._input_buffers == {}
    assert graph._output is None


def test_capture_on_warmup_stream_respects_external_override():
    import torch
    from phyai.runtime.cuda_graph_manager import capture_on_stream

    example = {"x": torch.ones(16, device="cuda")}
    for override in (None, torch.cuda.Stream()):
        streams = []

        def step(x):
            streams.append(torch.cuda.current_stream().cuda_stream)
            return x + 1

        graph = CudaGraph(num_warmup_iters=1, use_warmup_stream=True)
        with capture_on_stream(override):
            graph.capture(step, example)
        warmup, capture = streams
        if override is None:
            assert capture == warmup
        else:
            assert capture == override.cuda_stream
            assert capture != warmup
        torch.testing.assert_close(graph.replay(), example["x"] + 1)


def test_registered_graph_backend_owns_capture_and_replay(monkeypatch):
    from contextlib import contextmanager
    from types import ModuleType

    import torch

    import phyai.device as devices
    from phyai.device import DeviceBackend, GraphBackend, register_device_backend
    from phyai.parallel.state import Mode, current_mode
    from phyai.runtime import DeviceGraph

    # Meta tensors exercise another registered torch device type without hardware.
    active_index = 1

    @contextmanager
    def device_guard(device):
        nonlocal active_index
        previous = active_index
        if device.index is not None:
            active_index = device.index
        try:
            yield
        finally:
            active_index = previous

    module = ModuleType("test_meta_module")
    module.device = device_guard
    module.current_device = lambda: active_index
    module.current_stream = torch.cpu.current_stream
    module.Stream = lambda device: torch.cpu.Stream()
    module.stream = torch.cpu.stream
    events = []

    class Graph:
        def __init__(self):
            self.index = active_index

        def replay(self):
            assert active_index == self.index
            events.append("replay")

        def reset(self):
            assert active_index == self.index
            events.append("reset")

    pool = object()

    @contextmanager
    def capture(graph, **kwargs):
        assert current_mode() == Mode.GRAPH_CAPTURING
        assert isinstance(graph, Graph)
        assert kwargs["pool"] is pool
        events.append(kwargs["stream"])
        yield

    monkeypatch.setattr(devices, "_backends", devices._backends.copy())
    monkeypatch.setattr(
        torch, "get_device_module", lambda target: {"meta": module}[target]
    )
    register_device_backend(DeviceBackend("meta", graph=GraphBackend(Graph, capture)))
    graph = DeviceGraph(num_warmup_iters=1, use_warmup_stream=True, mempool=pool)
    x = torch.empty(4, device="meta")
    graph.capture(lambda x: x, {"x": x})
    assert isinstance(events[0], torch.cpu.Stream)
    assert graph.input_buffer("x") is not x
    active_index = 2
    assert graph.replay({"x": x}) is graph.input_buffer("x")
    assert active_index == 2
    graph.reset()
    assert active_index == 2
    assert not graph.is_captured
    assert events[1:] == ["replay", "reset"]

    def fail():
        assert active_index == 4
        if current_mode() == Mode.GRAPH_CAPTURING:
            raise ValueError("vendor capture failure")

    with pytest.raises(ValueError, match="vendor capture failure"):
        graph.capture(fail, {}, device="meta:4")
    assert events[-1] == "reset"
    assert active_index == 2
    assert not graph.is_captured


def test_failed_capture_can_be_retried_and_replayed_with_new_inputs():
    import torch
    from phyai.runtime import DeviceGraphError

    graph = CudaGraph(num_warmup_iters=0)
    sample = torch.zeros(4, device="cuda")

    def fail(x):
        x.add_(1)
        raise ValueError("test capture failure")

    with pytest.raises(ValueError, match="test capture failure"):
        graph.capture(fail, {"x": sample})
    assert not graph.is_captured
    graph.capture(lambda x: 2 * x, {"x": sample})
    output = graph.replay({"x": sample + 1})
    torch.testing.assert_close(output, sample + 2)
    assert graph.replay({"x": sample + 2}) is output
    torch.testing.assert_close(output, sample + 4)
    with pytest.raises(DeviceGraphError, match="unknown input"):
        graph.replay({"x": sample + 3, "unknown": sample})
    torch.testing.assert_close(graph.replay(), sample + 4)


@pytest.mark.multi_gpu
def test_capture_uses_input_device_and_restores_current_device():
    import torch

    from phyai.runtime import DeviceGraph, DeviceGraphError, capture_on_stream

    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    with torch.cuda.device(0):
        for index in (0, 1):
            device = torch.device("cuda", index)
            sample = torch.ones(4, device=device)
            graph = DeviceGraph(num_warmup_iters=1)
            observed = []

            def step(x):
                observed.append(torch.cuda.current_stream().device)
                return 2 * x

            graph.capture(step, {"x": sample})
            assert observed == [device, device]
            torch.testing.assert_close(graph.replay({"x": sample + 1}), sample + 3)
            assert torch.cuda.current_device() == 0

        with capture_on_stream(torch.cuda.Stream(device=0)):
            with pytest.raises(DeviceGraphError, match="Capture stream is on cuda:0"):
                DeviceGraph().capture(step, {"x": sample})

        graph = DeviceGraph()
        with pytest.raises(
            DeviceGraphError, match="All graph inputs must be on cuda:0"
        ):
            graph.capture(step, {"x": sample}, device="cuda:0")
        graph.capture(lambda: sample + 1, {}, device="cuda:1")
        torch.testing.assert_close(graph.replay(), sample + 1)
        graph.reset()
        assert torch.cuda.current_device() == 0
