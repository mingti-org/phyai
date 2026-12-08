from __future__ import annotations

import pytest
import torch
from transformers import BatchFeature

from tools.ci.rtc_test_support import (
    build_fake_pi_flow,
    default_parity_config,
    make_pi_condition,
)


_UNIFORM_D2_GOLDEN = (
    {
        "loss": 0.29087063670158386,
        "gradient": [0.06676649302244186, -0.08916545659303665, 0.08174077421426773],
        "update": [-0.009999990463256836, 0.01000000536441803, -0.009999997913837433],
        "weight": [0.3400000035762787, -0.1899999976158142, 0.09000000357627869],
    },
    {
        "loss": 0.2867935597896576,
        "gradient": [0.1005968302488327, -0.059219446033239365, 0.10638142377138138],
        "update": [-0.009857088327407837, 0.009746834635734558, -0.009950853884220123],
        "weight": [0.33014291524887085, -0.18025316298007965, 0.08004914969205856],
    },
    {
        "loss": 0.2901359498500824,
        "gradient": [0.13326889276504517, -0.029294129461050034, 0.12698791921138763],
        "update": [-0.009773820638656616, 0.009050503373146057, -0.009926758706569672],
        "weight": [0.32036909461021423, -0.1712026596069336, 0.07012239098548889],
    },
)


def test_pi_training_rtc_matches_uniform_optimizer_golden() -> None:
    """Lock the canonical training-RTC feature boundary to its optimizer golden."""

    flow = build_fake_pi_flow(
        default_parity_config(),
        weight=torch.tensor([0.35, -0.20, 0.10]),
    )
    optimizer = torch.optim.AdamW(
        [flow.weight],
        lr=0.01,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
    )
    for step, expected in enumerate(_UNIFORM_D2_GOLDEN):
        base = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
        actions = torch.sin(base * 0.17 + step * 0.11)
        noise = torch.cos(base * 0.13 + step * 0.07)
        times = torch.tensor([0.25 + step * 0.01, 0.75 - step * 0.01])
        optimizer.zero_grad(set_to_none=True)
        output = flow(
            make_pi_condition(2, 3),
            BatchFeature({}),
            BatchFeature(
                {
                    "state": torch.zeros(2, 1, 3),
                    "action": actions,
                    "action_mask": torch.ones(2, 4, 3, dtype=torch.bool),
                }
            ),
            noise=noise,
            time=times,
            rtc_prefix_seeds=torch.tensor([1, 0]),
        )
        output["loss"].backward()
        before = flow.weight.detach().clone()
        optimizer.step()

        assert float(output["loss"].detach()) == pytest.approx(expected["loss"], rel=0.0, abs=0.0)
        torch.testing.assert_close(
            flow.weight.grad,
            torch.tensor(expected["gradient"]),
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            flow.weight.detach() - before,
            torch.tensor(expected["update"]),
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            flow.weight.detach(),
            torch.tensor(expected["weight"]),
            rtol=0.0,
            atol=0.0,
        )
