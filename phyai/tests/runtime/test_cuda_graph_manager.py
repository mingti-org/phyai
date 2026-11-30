"""Lifecycle coverage for the CUDA graph wrapper."""

from phyai.runtime.cuda_graph_manager import CudaGraph


class _FakeTorchGraph:
    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1


def test_cuda_graph_reset_releases_captured_state():
    graph = CudaGraph()
    fake = _FakeTorchGraph()
    graph._captured = True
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
