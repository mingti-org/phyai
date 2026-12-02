"""Qualified-shape prefix graphs with the existing eager fallback and metadata path."""

from __future__ import annotations
import hashlib, inspect, types
from pathlib import Path

_STATE = "_phyai33_prefix_graph_state"


def install(scheduler, target_ms=(528, 560)):
    llm = scheduler.llm_runner
    if hasattr(llm, _STATE):
        raise RuntimeError("Stage33 prefix graphs already installed")
    targets = tuple(sorted(set(map(int, target_ms))))
    if not targets or any(m <= 0 or m > llm.n_per_sample for m in targets):
        raise ValueError("Invalid graph shape selection")
    old_forward = llm.forward
    old_graph_mode = llm.use_cuda_graph
    old_graphs = llm.graphs
    state = dict(
        original_forward=old_forward,
        original_mode=old_graph_mode,
        original_graphs=old_graphs,
        target_ms=list(targets),
        host_forward_calls={},
        fallback_calls={},
        graphs_valid=False,
    )
    setattr(llm, _STATE, state)
    try:
        llm.use_cuda_graph = True
        llm.graphs = {}
        llm.setup(list(targets))
        assert tuple(sorted(llm.graphs)) == targets
        state["graphs_valid"] = True

        def forward(self, batch, *, n_per_sample=None):
            n_ps = self.n_per_sample if n_per_sample is None else int(n_per_sample)
            if n_ps in self.graphs:
                state["host_forward_calls"][n_ps] = (
                    state["host_forward_calls"].get(n_ps, 0) + 1
                )
                return old_forward(batch, n_per_sample=n_ps)
            # plan_inference has already updated this same wrapper handle with
            # the current actual lengths and KV indices. Use the original
            # eager body with that plan, without reallocating metadata buffers.
            state["fallback_calls"][n_ps] = state["fallback_calls"].get(n_ps, 0) + 1
            self._fwd(
                hidden_states=batch.hidden_states,
                position_ids=batch.position_ids,
                write_indices=batch.write_indices,
            )
            return None

        llm.forward = types.MethodType(forward, llm)
        scheduler._last_layout_key = None
        return audit(scheduler)
    except BaseException:
        llm.forward = old_forward
        llm.use_cuda_graph = old_graph_mode
        llm.graphs = old_graphs
        delattr(llm, _STATE)
        raise


def audit(scheduler):
    llm = scheduler.llm_runner
    s = getattr(llm, _STATE)
    path = Path(inspect.getsourcefile(type(llm)))
    return dict(
        target_ms=s["target_ms"],
        captured_shapes=sorted(llm.graphs),
        graphs_valid=s["graphs_valid"],
        host_forward_calls=dict(s["host_forward_calls"]),
        fallback_calls=dict(s["fallback_calls"]),
        fallback="Uncaptured shapes call the original eager _fwd using the currently replayed metadata plan",
        runner_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        math="No model operations, quantization scopes, attention algorithm, or rounding formulas replaced",
    )


def restore(scheduler):
    llm = scheduler.llm_runner
    if not hasattr(llm, _STATE):
        return dict(restored=False)
    s = getattr(llm, _STATE)
    result = audit(scheduler)
    llm.forward = s["original_forward"]
    llm.use_cuda_graph = s["original_mode"]
    llm.graphs = s["original_graphs"]
    delattr(llm, _STATE)
    scheduler._last_layout_key = None
    # The caller must set up/replan runners after restoring graph ownership.
    return dict(restored=True, recapture_required=True, prior_audit=result)
