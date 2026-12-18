"""Device graph capture and replay primitives shared by every model runner.

A :class:`DeviceGraph` owns one native device graph plus its
static input buffers. Each runner's ``forward`` resolves to the same
two-step sequence:

    1. ``graph.input_buffer(name).copy_(actual_input)``  per input
    2. ``graph.replay()``                                # captured kernels run

The output tensors returned by the captured ``fn`` are themselves static
(allocated inside the capture region) and refilled every replay; the
runner reads them by reference.

The capture path follows the standard PyTorch warmup pattern: run the
function on a side stream a few times so the device allocator
finalises every workspace before capture, then enter the graph context
and run once more to record the kernel sequence.

Multiple shape buckets — e.g. one graph per padded prefix length — are
managed by :class:`DeviceGraphRegistry`, a small key->graph dict so the
runner can pick the right graph at replay time without an ``if`` ladder.

Captureability of external state
--------------------------------
The captured ``fn`` may freely call into non-graph-aware code (e.g.
:func:`flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper.run`) as
long as every kernel launch reads from / writes to tensors with stable
storage between captures. Any metadata buffer the kernels read (paged
KV indices, etc.) must therefore be **pre-allocated once** by the
caller and updated in place via ``.copy_()`` rather than reassigned.
The ``flashinfer`` wrapper supports exactly this when constructed with
``use_cuda_graph=True`` and the four ``paged_kv_*_buf`` arguments. The
:class:`DeviceGraph` itself is agnostic to that contract — it just hands
control to ``fn`` inside the capture region.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from functools import cache, partial
from types import ModuleType
from typing import Any, Callable, Generator, Hashable

import torch

from phyai.device import CapturedGraph, current_device, get_device_backend, parse_device
from phyai.parallel.state import graph_capture

_capture_stream_override: ContextVar["torch.Stream | None"] = ContextVar(
    "phyai_cuda_graph_capture_stream", default=None
)


def _workspace_follows_the_warmup_stream(device: torch.device) -> bool:
    from phyai.kernel.device import probe_device

    return probe_device(device).vendor == "iluvatar"


@contextlib.contextmanager
def capture_on_stream(stream: "torch.Stream | None") -> Generator[None]:
    """Pin all :meth:`DeviceGraph.capture` calls in this scope onto ``stream``.

    Use it around model / runner construction that captures graphs, when the
    capture must land on a specific (e.g. green-context) stream so the captured
    kernels are confined to that stream's SM partition::

        with vgpu.activate(), capture_on_stream(vgpu.stream):
            engine = build_engine(...)   # graphs captured on the green stream

    Passing ``None`` temporarily restores the default capture stream.
    """
    token = _capture_stream_override.set(stream)
    try:
        yield
    finally:
        _capture_stream_override.reset(token)


def capture_stream_overridden() -> bool:
    """Whether graph capture is pinned to an externally supplied stream."""
    return _capture_stream_override.get() is not None


@cache
def _default_capture_stream(device: torch.device, module: ModuleType) -> torch.Stream:
    # Shared graph pools need a consistent capture stream on each device.
    return module.Stream(device=device)


class DeviceGraphError(RuntimeError):
    """Raised when a :class:`DeviceGraph` operation is invoked out of order."""


class DeviceGraph:
    """A single captured graph with its static input buffers.

    Parameters
    ----------
    num_warmup_iters:
        How many side-stream warmup iterations to run before capture.
        Three is enough to flush every workspace allocation flashinfer
        and friends do on their first call. Bumped to four when capture
        ever races against a JIT autotuner.
    mempool:
        Optional native graph pool handle to share allocations across graphs.
    use_warmup_stream:
        Capture on the warmup stream when a kernel owns stream-local plans.
        An explicit capture stream still takes precedence.

    Lifecycle
    ---------
    ::

        graph = DeviceGraph()
        graph.capture(fn, example_inputs)   # one-shot
        out   = graph.replay(actual_inputs)  # called many times

    Re-capturing into the same instance is rejected — construct a new
    one for the new shape (or use :class:`DeviceGraphRegistry`).

    Output references
    -----------------
    :meth:`replay` returns whatever ``fn`` returned at capture time.
    Nested structures are returned by reference; tensor storage is
    stable across replays, so callers should ``.clone()`` outputs they
    intend to retain past the next replay.
    """

    def __init__(
        self,
        *,
        num_warmup_iters: int = 3,
        mempool: object = None,
        use_warmup_stream: bool = False,
    ) -> None:
        if num_warmup_iters < 0:
            raise ValueError(
                f"num_warmup_iters must be non-negative, got {num_warmup_iters}."
            )
        self._graph: CapturedGraph | None = None
        self._device_context: Callable[[], contextlib.AbstractContextManager] = (
            contextlib.nullcontext
        )
        self._input_buffers: dict[str, torch.Tensor] = {}
        self._output: Any = None
        self.num_warmup_iters = int(num_warmup_iters)
        self.mempool = mempool
        self.use_warmup_stream = use_warmup_stream

    @property
    def is_captured(self) -> bool:
        return self._graph is not None

    def input_buffer(self, name: str) -> torch.Tensor:
        """Return the static input buffer for ``name``.

        Mutating this buffer in place (e.g. ``buf.copy_(new)``) before
        :meth:`replay` is the supported way to feed new values into the
        captured graph.
        """
        if not self.is_captured:
            raise DeviceGraphError("DeviceGraph has not been captured yet.")
        try:
            return self._input_buffers[name]
        except KeyError as e:
            raise DeviceGraphError(
                f"unknown input buffer {name!r}; known names are "
                f"{sorted(self._input_buffers)!r}."
            ) from e

    def input_buffers(self) -> dict[str, torch.Tensor]:
        """Read-only view of the static input buffer dict."""
        if not self.is_captured:
            raise DeviceGraphError("DeviceGraph has not been captured yet.")
        return dict(self._input_buffers)

    def capture(
        self,
        fn: Callable[..., Any],
        example_inputs: dict[str, torch.Tensor],
        *,
        device: torch.device | str | None = None,
    ) -> None:
        """Warm up ``fn`` on a side stream and capture it on the input device.

        All examples must be tensors on one device. Their contents seed the
        static buffers used for warmup, capture and subsequent replays.
        Pass ``device`` for a zero-input function that closes over tensors
        outside the current device. A capture stream also supplies its device.

        ``fn`` is called as ``fn(**input_buffers)`` so the keys in
        ``example_inputs`` should match its keyword-only parameter names.
        """
        if self.is_captured:
            raise DeviceGraphError(
                "DeviceGraph already captured; call reset() or construct a new "
                "instance before capturing a different fn / shape."
            )
        device = parse_device(device) if device is not None else None
        for name, tensor in example_inputs.items():
            if not isinstance(tensor, torch.Tensor):
                raise DeviceGraphError(
                    f"example_inputs[{name!r}] must be a Tensor, got {type(tensor)!r}."
                )
            if device is not None and (
                tensor.device.type != device.type
                or (device.index is not None and tensor.device.index != device.index)
            ):
                raise DeviceGraphError(
                    f"All graph inputs must be on {device}, got {name!r} on {tensor.device}."
                )
            device = tensor.device

        override = _capture_stream_override.get()
        if device is None:
            # A zero-argument graph can close over tensors on the current device.
            device = override.device if override is not None else current_device()
        backend = get_device_backend(device)
        graph_backend = backend.graph
        if graph_backend is None:
            raise DeviceGraphError(f"Graph capture is unavailable for {device}.")

        module = backend.module
        with module.device(device):
            if device.index is None:
                device = torch.device(device.type, module.current_device())
            if override is not None and override.device != device:
                raise DeviceGraphError(
                    f"Capture stream is on {override.device}, but the graph targets {device}."
                )
            buffers = {name: t.clone() for name, t in example_inputs.items()}
            # Warm up on a normal stream even when capture uses a green context.
            current = module.current_stream(device)
            warmup = module.Stream(device=device)
            warmup.wait_stream(current)
            with module.stream(warmup):
                for _ in range(self.num_warmup_iters):
                    fn(**buffers)
            current.wait_stream(warmup)

            capture_stream = override
            if capture_stream is None:
                # ixblas and ixinfer keep their workspace on the stream that
                # first allocated it. Warmup runs on `warmup`; capturing on a
                # second stream makes the first GEMM or FMHA allocate again
                # and invalidates the capture.
                capture_stream = (
                    warmup
                    if self.use_warmup_stream
                    or _workspace_follows_the_warmup_stream(device)
                    else _default_capture_stream(device, module)
                )
            if capture_stream is not warmup:
                capture_stream.wait_stream(warmup)

            graph = graph_backend.create()
            try:
                with (
                    graph_capture(),
                    graph_backend.capture(
                        graph, pool=self.mempool, stream=capture_stream
                    ),
                ):
                    output = fn(**buffers)
            except BaseException:
                graph.reset()
                raise

        self._input_buffers = buffers
        self._output = output
        self._device_context = partial(module.device, device)
        self._graph = graph

    def replay(self, inputs: dict[str, torch.Tensor] | None = None) -> Any:
        """Copy ``inputs`` into the static buffers and replay the graph.

        ``inputs`` may be ``None`` — the previously buffered values are
        re-used (handy for repeated denoise steps where only a couple of
        buffers change between iterations and the rest stay constant).

        Returns whatever ``fn`` produced at capture time. Tensor storage
        is reused across replays — clone the result if you need to keep
        it past the next replay.
        """
        if self._graph is None:
            raise DeviceGraphError("DeviceGraph.replay() called before capture().")
        if inputs is not None:
            for name, t in inputs.items():
                buf = self._input_buffers.get(name)
                if buf is None:
                    raise DeviceGraphError(
                        f"unknown input {name!r}; known names are "
                        f"{sorted(self._input_buffers)!r}."
                    )
                if t.shape != buf.shape:
                    raise DeviceGraphError(
                        f"input {name!r} shape {tuple(t.shape)} does not match "
                        f"captured buffer shape {tuple(buf.shape)}."
                    )
        with self._device_context():
            if inputs:
                for name, tensor in inputs.items():
                    self._input_buffers[name].copy_(
                        tensor, non_blocking=tensor.device.type != "cpu"
                    )
            self._graph.replay()
        return self._output

    def reset(self) -> None:
        """Destroy the captured executable and release graph-held tensors."""
        if self._graph is not None:
            with self._device_context():
                self._graph.reset()
        self._device_context = contextlib.nullcontext
        self._graph = None
        self._input_buffers = {}
        self._output = None


class DeviceGraphRegistry:
    """Key -> :class:`DeviceGraph` dict for shape-bucketed dispatch.

    Runners that capture multiple graphs (e.g. one per padded prefix
    length, or one per ``B`` value) hold a registry and look up by
    shape key at forward time. No type magic — keys are arbitrary
    hashables; the runner picks the convention.
    """

    def __init__(self) -> None:
        self._graphs: dict[Hashable, DeviceGraph] = {}

    def register(self, key: Hashable, graph: DeviceGraph) -> None:
        if key in self._graphs:
            raise DeviceGraphError(
                f"key {key!r} already registered; explicit deregister + "
                f"reregister is required to overwrite."
            )
        if not graph.is_captured:
            raise DeviceGraphError(
                f"cannot register graph for key {key!r}: graph has not been "
                f"captured yet."
            )
        self._graphs[key] = graph

    def deregister(self, key: Hashable) -> DeviceGraph:
        try:
            return self._graphs.pop(key)
        except KeyError as e:
            raise DeviceGraphError(f"unknown key {key!r}.") from e

    def get(self, key: Hashable) -> DeviceGraph | None:
        return self._graphs.get(key)

    def has(self, key: Hashable) -> bool:
        return key in self._graphs

    def __contains__(self, key: Hashable) -> bool:
        return key in self._graphs

    def __getitem__(self, key: Hashable) -> DeviceGraph:
        try:
            return self._graphs[key]
        except KeyError as e:
            raise DeviceGraphError(
                f"unknown key {key!r}; registered keys: "
                f"{sorted(map(repr, self._graphs))}."
            ) from e

    def __len__(self) -> int:
        return len(self._graphs)

    def keys(self):
        return self._graphs.keys()


# Keep the names used by existing runners and external callers.
CudaGraph = DeviceGraph
CudaGraphError = DeviceGraphError
CudaGraphRegistry = DeviceGraphRegistry


__all__ = [
    "CudaGraph",
    "CudaGraphError",
    "CudaGraphRegistry",
    "DeviceGraph",
    "DeviceGraphError",
    "DeviceGraphRegistry",
    "capture_on_stream",
    "capture_stream_overridden",
]
