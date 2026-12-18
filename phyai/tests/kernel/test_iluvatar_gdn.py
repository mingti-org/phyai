"""Iluvatar GDN contracts across recurrent and chunked prefill."""

import math

import pytest
import torch

from phyai.kernel.device import probe_device

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or probe_device().vendor != "iluvatar",
    reason="requires an Iluvatar CoreX GPU",
)


def _inputs(tokens, batch=1):
    shape = (tokens,) if batch is None else (batch, tokens)
    q = torch.zeros(*shape, 1, 64, device="cuda", dtype=torch.float16)
    q[..., 0] = 1
    a = torch.zeros_like(q[..., 0])
    log = torch.zeros(1, device="cuda")
    return q, torch.zeros_like(q), torch.zeros_like(q), a, a, log, log


def _state(rows, value):
    return torch.full((rows, 1, 64, 64), value, dtype=torch.float32, device="cuda")


@pytest.mark.parametrize("case", ["weighted_key", "state_precision", "decay"])
def test_gdn_chunk_keeps_state_contributions(case):
    from phyai_kernel.iluvatar.gdn import (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule,
    )

    q, k, v, a, _, log, bias = _inputs(65)
    b = torch.zeros_like(a)
    initial = _state(1, 0)
    if case == "weighted_key":
        k[:, 0, :, 0] = 1
        initial[..., 0] = 2.0**30
        log = torch.full_like(log, math.log(30))
    elif case == "state_precision":
        q, k, v = (x.bfloat16() for x in (q, k, v))
        q[..., 1] = -1
        initial[..., 0] = 1 + 2.0**-10
        initial[..., 1] = 1
    else:
        q, k, v = (x.float() for x in (q, k, v))
        initial[..., 0] = 2.0**120
        log = torch.full_like(log, math.log(80))
        a[:, 2:] = -100
    args = (q, k, v, a, b, log, bias)
    kwargs = dict(initial_state=initial, scale=1.0, use_qk_l2norm=False)
    expected, state = fused_recurrent_gated_delta_rule(
        *args, output_state=torch.empty_like(initial), **kwargs
    )
    actual, final = chunk_gated_delta_rule(
        *args, output_state=torch.empty_like(initial), **kwargs
    )
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=0)
    torch.testing.assert_close(final, state, rtol=2e-4, atol=0)


@pytest.mark.parametrize("tokens", [33, 97])
def test_gdn_interval_decay_after_large_gate_on_replay(tokens):
    from phyai_kernel.iluvatar.gdn import (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule,
    )

    q, k, v, a, _, _, bias = _inputs(tokens)
    log = torch.full_like(bias, 20)
    a.fill_(-21)
    b = torch.zeros_like(a)
    args = (q, k, v, a, b, log, bias)
    final = _state(1, 0)
    reference = torch.empty_like(final)
    kwargs = dict(scale=1.0, use_qk_l2norm=False)
    chunk_gated_delta_rule(*args, output_state=final, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, _ = chunk_gated_delta_rule(*args, output_state=final, **kwargs)

    # Move the reset across solve tiles and chunk boundaries without recapture.
    for pos in (0, 15, 31) if tokens == 33 else (0, 31, 63, 95):
        k.zero_()
        v.zero_()
        k[:, pos, :, 0] = 1
        v[:, pos] = 1
        if pos:
            k[:, pos + 1, :, 0] = 0.5
        a.fill_(-21)
        a[:, pos] = 1
        graph.replay()
        ref, _ = fused_recurrent_gated_delta_rule(
            *args, output_state=reference, **kwargs
        )
        torch.testing.assert_close(out, ref, rtol=2e-3, atol=1e-6)
        torch.testing.assert_close(final, reference, rtol=2e-4, atol=1e-10)
        if pos == 0:
            assert out[0, 1, 0, 0].item() == pytest.approx(0.3461, abs=2e-4)

    # exp(-18) is too small for 1 + exp(-18) to differ from 1 in FP32.
    log.fill_(17)
    a.fill_(-18)
    graph.replay()
    ref, _ = fused_recurrent_gated_delta_rule(*args, output_state=reference, **kwargs)
    torch.testing.assert_close(out, ref, rtol=2e-3, atol=1e-6)
    torch.testing.assert_close(final, reference, rtol=2e-4, atol=1e-10)


@pytest.mark.parametrize("tokens", [32, 33])
def test_gdn_normalizes_large_finite_bf16_rows(tokens):
    from phyai_kernel.iluvatar.gdn import chunk_gated_delta_rule

    q, k, v, a, b, log, bias = _inputs(tokens)
    q, k, v = (x.bfloat16() for x in (q, k, v))
    q.zero_()
    q[:, 0, :, 0] = k[:, 0, :, 0] = 1
    q[:, 1] = k[:, 1] = 1
    v.fill_(1)
    expected, state = chunk_gated_delta_rule(
        q, k, v, a, b, log, bias, output_state=_state(1, 0)
    )
    huge = torch.finfo(q.dtype).max
    out, final = chunk_gated_delta_rule(
        q * huge, k * huge, v, a, b, log, bias, output_state=_state(1, 0)
    )
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=0)
    torch.testing.assert_close(final, state, rtol=1e-4, atol=0)


@pytest.mark.parametrize("tokens", [0, 32, 33])
def test_gdn_rejects_invalid_destinations_before_state_writes(tokens):
    from phyai_kernel.iluvatar.gdn import chunk_gated_delta_rule as run

    args = _inputs(tokens, batch=2)
    dest = _state(2, 7)
    for output in (args[0].flatten(), torch.empty_like(args[0], device="cpu")):
        with pytest.raises(ValueError, match="output must have shape"):
            run(*args, output_state=dest, output=output)
    with pytest.raises(ValueError, match="initial_state"):
        run(*args, initial_state=dest[:1], output_state=dest)
    with pytest.raises(ValueError, match="output_state"):
        run(*args, output_state=dest[:1])
    torch.testing.assert_close(dest, _state(2, 7))


@pytest.mark.parametrize("tokens", [32, 33, 129])
def test_gdn_preserves_large_state_and_stages_aliased_query(tokens):
    from phyai_kernel.iluvatar.gdn import chunk_gated_delta_rule as run

    args = _inputs(tokens)
    initial = _state(1, 0)
    initial[..., 0] = 70000
    final = torch.empty_like(initial)
    out, _ = run(
        *args,
        initial_state=initial,
        output_state=final,
        output=args[0],
        use_qk_l2norm=False,
    )
    assert out is args[0]
    # With zero keys and gate logits, the state halves at every token.
    decay = 0.5 ** torch.arange(1, tokens + 1, dtype=torch.float32, device="cuda")
    expected = (70000 / 8 * decay).view(1, tokens, 1, 1).expand_as(out)
    torch.testing.assert_close(out, expected.half(), rtol=0.002, atol=1e-6)
    torch.testing.assert_close(final, initial * decay[-1], rtol=0.002, atol=1e-6)


@pytest.mark.parametrize("tokens", [32, 33])
def test_gdn_ragged_offsets_checked_on_replay(tokens):
    from phyai_kernel.iluvatar.gdn import chunk_gated_delta_rule as run

    args = _inputs(tokens, batch=None)
    initial = _state(3, 8)
    final = _state(3, 7).transpose(-1, -2)
    offsets = torch.tensor([0, 0, 2, tokens], device="cuda")
    kwargs = dict(
        initial_state=initial,
        output_state=final,
        cu_seqlens=offsets,
        use_qk_l2norm=False,
    )
    with pytest.raises(ValueError, match="cu_seqlens"):
        run(*args, cu_seqlens=torch.tensor([0, tokens + 1]))
    run(*args, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, _ = run(*args, **kwargs)
    graph.replay()
    torch.testing.assert_close(final[0], initial[0])
    torch.testing.assert_close(out[2], torch.full_like(out[2], 0.5))
    for values in (
        [1, 1, 2, tokens],
        [0, 2, 1, tokens],
        [0, 1, 2, tokens - 1],
        [0, 1, 2, tokens + 1],
        [0, 1, 2, 2**32 + tokens],
    ):
        offsets.copy_(torch.tensor(values, device="cuda"))
        final.fill_(7)
        graph.replay()
        torch.testing.assert_close(out, torch.zeros_like(out))
        torch.testing.assert_close(final, _state(3, 7))
    offsets.copy_(torch.tensor([0, 1, tokens, tokens], device="cuda"))
    graph.replay()
    torch.testing.assert_close(out[1], torch.full_like(out[1], 0.5))
    torch.testing.assert_close(final[-1], initial[-1])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_gdn_alignment_preserves_reduction_order(dtype):
    from phyai_kernel.iluvatar.gdn import fused_recurrent_gated_delta_rule as run

    q = torch.ones(129, dtype=dtype, device="cuda")[1:].view(1, 1, 1, 128)
    state = torch.zeros(1, 1, 4, 128, device="cuda", dtype=torch.float32)
    # Adding column 64 to column 0 before cancellation loses the small term.
    state[..., 0] = 2.0**30
    state[..., 1] = -(2.0**30)
    state[..., 64] = 1.0
    v = q.new_zeros((1, 1, 1, 4))
    gate = v[..., 0]
    bias = state.new_zeros(1)
    # Force unit decay so exp/softplus rounding cannot affect this test.
    args = (torch.zeros_like(q), v, torch.full_like(gate, -1000), gate, bias, bias)
    for query in (q, q.clone()):
        out, final = run(
            query,
            *args,
            initial_state=state,
            output_state=torch.empty_like(state),
            scale=1.0,
            use_qk_l2norm=False,
        )
        torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)
        torch.testing.assert_close(final, state, rtol=0, atol=0)


def test_empty_direct_chunk_snapshots_overlapping_state():
    from phyai_kernel.iluvatar.gdn_triton import chunk_gated_delta_rule_triton

    pool = _state(3, 1)
    pool[1].fill_(2)
    original = pool[:2].clone()
    chunk_gated_delta_rule_triton(
        *_inputs(0, batch=2), initial_state=pool[:2], output_state=pool[1:]
    )
    torch.testing.assert_close(pool[1:], original)


def test_empty_ragged_gdn_skips_launch(monkeypatch):
    from phyai_kernel.iluvatar import gdn

    monkeypatch.setattr(gdn, "_load", lambda: pytest.fail("unexpected native launch"))
    args = _inputs(0, batch=None)
    offsets = torch.zeros(4, dtype=torch.int32, device="cuda")
    out, state = gdn.fused_recurrent_gated_delta_rule(*args, cu_seqlens=offsets)
    assert out.numel() == 0 and state is None
    monkeypatch.setattr(gdn, "INT_MAX", 2)
    with pytest.raises(ValueError, match="launch exceeds"):
        gdn.fused_recurrent_gated_delta_rule(
            *args, cu_seqlens=offsets, output_state=_state(3, 0)
        )


def test_gdn_chunk_capacity_counts_only_nonempty_sequences(monkeypatch):
    from phyai_kernel.iluvatar import gdn_triton

    tokens = 33
    original = gdn_triton._prepare_chunk_indices_static

    def check_capacity(cu, chunk_size, nt_max):
        assert nt_max == tokens
        return original(cu, chunk_size, nt_max)

    monkeypatch.setattr(gdn_triton, "_prepare_chunk_indices_static", check_capacity)
    offsets = torch.arange(tokens + 1, device="cuda").repeat_interleave(3)
    initial = _state(offsets.numel() - 1, 8)
    final = torch.empty_like(initial)
    out, _ = gdn_triton.chunk_gated_delta_rule_triton(
        *_inputs(tokens, batch=None),
        cu_seqlens=offsets,
        initial_state=initial,
        output_state=final,
        use_qk_l2norm=False,
    )
    expected = initial.clone()
    expected[2::3] *= 0.5
    torch.testing.assert_close(final, expected)
    torch.testing.assert_close(out, torch.full_like(out, 0.5))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_gdn_indexed_decode_bounds_on_replay(dtype):
    from phyai_kernel.iluvatar.gdn import fused_recurrent_gated_delta_rule as run

    args = _inputs(1)
    # Keep extra backing rows to catch out-of-view reads and writes.
    src, dest = _state(3, 8), _state(3, 7)
    src_idx = torch.zeros(1, device="cuda", dtype=dtype)
    dst_idx = torch.ones_like(src_idx)
    kwargs = dict(
        initial_state=src[:1],
        output_state=dest[:2],
        state_indices=src_idx,
        output_state_indices=dst_idx,
        use_qk_l2norm=False,
    )
    run(*args, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, _ = run(*args, **kwargs)
    invalid = [-1, 2] + ([2**32] if dtype == torch.int64 else [])
    for i in invalid:
        dest.fill_(7)
        src_idx.fill_(i)
        dst_idx.zero_()
        graph.replay()
        torch.testing.assert_close(out, torch.zeros_like(out))
        torch.testing.assert_close(dest, _state(3, 7))
        src_idx.zero_()
        dst_idx.fill_(i)
        graph.replay()
        torch.testing.assert_close(out, torch.full_like(out, 0.5))
        torch.testing.assert_close(dest, _state(3, 7))
    dst_idx.fill_(1)
    graph.replay()
    torch.testing.assert_close(dest[1:2], _state(1, 4))


@pytest.mark.parametrize("implicit", [False, True])
def test_gdn_duplicate_writers_on_replay(implicit):
    from phyai_kernel.iluvatar.gdn import fused_recurrent_gated_delta_rule as run

    args = _inputs(1, batch=2)
    args[1][:, :, :, 0] = 1
    args[2][1].fill_(4)
    src = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    dst = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    pool = _state(2, 8)

    def step():
        return run(
            *args,
            scale=1,
            initial_state=pool,
            output_state=pool,
            state_indices=src,
            output_state_indices=None if implicit else dst,
            use_qk_l2norm=False,
        )[0]

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step()
    for inputs, outputs, expected, rows in (
        ([0, 1], [0, 1], [2, 4], [2, 4]),
        ([0, 0] if implicit else [0, 1], [0, 0], [2, 4], [2, 8]),
        ([-1, 0], [0, 0], [0, 4], [4, 8]),
    ):
        pool.fill_(8)
        src.copy_(torch.tensor(inputs, device="cuda"))
        dst.copy_(torch.tensor(outputs, device="cuda"))
        graph.replay()
        for i in range(2):
            torch.testing.assert_close(out[i], torch.full_like(out[i], expected[i]))
            row = pool[i, ..., 0]
            torch.testing.assert_close(row, torch.full_like(row, rows[i]))
