"""The diagnostic norm oracle excludes layout rounding without dtype changes."""

from __future__ import annotations

import os

import pytest
import torch

from tools.ci.pi05_matched_updates import clip_unsharded_grad_norm_fp64_


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1" or not torch.cuda.is_available(),
                reason="Explicit GPU allocation and opt-in required",
            ),
        ),
    ],
)
def test_regrouped_full_gradients_and_two_adam_updates(device):
    torch.manual_seed(74)
    pieces = [torch.randn(n, device=device).bfloat16() for n in (3072, 33, 1024, 11)]

    def make(flat):
        values = [torch.cat(pieces)] if flat else pieces
        model = torch.nn.ParameterList([torch.nn.Parameter(v.clone()) for v in values])
        model.append(torch.nn.Parameter(torch.ones(17, device=device)))
        model.append(torch.nn.Parameter(torch.ones(5, device=device)))
        return model

    native, candidate = make(False), make(True)
    opts = [torch.optim.AdamW(m.parameters(), lr=0.01, foreach=False) for m in (native, candidate)]
    for step in range(2):
        grads = [(v.float() * (0.013 + step * 0.002)).bfloat16() for v in pieces]
        for p, g in zip(list(native)[:-2], grads, strict=True):
            p.grad = g.clone()
        candidate[0].grad = torch.cat(grads)
        for model in (native, candidate):
            model[-2].grad = torch.arange(17, device=device).float() / 10
        before = [p.dtype for p in candidate]
        left = clip_unsharded_grad_norm_fp64_(native, 0.25)
        right = clip_unsharded_grad_norm_fp64_(candidate, 0.25)
        torch.testing.assert_close(left, right, rtol=0, atol=0)
        torch.testing.assert_close(torch.cat([p.grad for p in list(native)[:-2]]), candidate[0].grad, rtol=0, atol=0)
        assert candidate[-1].grad is None and [p.dtype for p in candidate] == before
        for opt in opts:
            opt.step()
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                torch.cat([opts[0].state[p][key] for p in list(native)[:-2]]),
                opts[1].state[candidate[0]][key],
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                opts[0].state[native[-2]][key], opts[1].state[candidate[-2]][key], rtol=0, atol=0
            )
        torch.testing.assert_close(torch.cat([p.detach() for p in list(native)[:-2]]), candidate[0], rtol=0, atol=0)
        torch.testing.assert_close(native[-2], candidate[-2], rtol=0, atol=0)
        for opt in opts:
            opt.zero_grad(set_to_none=True)


def test_shared_parameters_empty_gradients_and_nonfinite_rejection():
    model = torch.nn.Module()
    model.a = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    model.b = model.a
    assert clip_unsharded_grad_norm_fp64_(model, 1).item() == 0
    model.a.grad = torch.tensor([3.0, 4.0])
    assert clip_unsharded_grad_norm_fp64_(model, 1).item() == 5
    model.a.grad[0] = float("nan")
    before = model.a.grad.clone()
    with pytest.raises(ValueError, match="Non-finite"):
        clip_unsharded_grad_norm_fp64_(model, 1)
    torch.testing.assert_close(model.a.grad, before, equal_nan=True)


def test_distributed_oracle_is_rejected(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    with pytest.raises(ValueError, match="unsharded rank"):
        clip_unsharded_grad_norm_fp64_(torch.nn.Linear(2, 2), 1)
