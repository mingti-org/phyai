"""Pi0.5 GEMM eligibility at a linear call site, independent of the CUDA architecture."""

import pytest
import torch

from phyai.kernel.bootstrap import kernel_selector_scope
from phyai.kernel.execution import execution_phase
from phyai.kernel.policy import policy_from_mapping
from phyai.kernel.registry import build_catalog
from phyai.kernel.selector import Selector
from phyai.kernel.sm110 import SM110_GEMM
from phyai.kernel.types import KernelQuery, ModelContext
from phyai.layers.linear import ReplicatedLinear, resolve_linear_kernel
from phyai.layers.linear.backends import sm110


@pytest.fixture
def thor_selector(monkeypatch):
    monkeypatch.setattr(
        "phyai.kernel.selector.library_facts",
        lambda names: {f"lib.{name}": True for name in names},
    )
    catalog = build_catalog()
    policy = policy_from_mapping(
        {
            "rules": [
                {
                    "match": {"op": "gemm"},
                    "prefer": [SM110_GEMM, "flashinfer.gemm.bf16"],
                }
            ]
        },
        catalog,
    )
    return Selector(catalog, policy, device="nvidia:sm110", model=ModelContext("pi05"))


@pytest.mark.parametrize(
    "m,n,k,bias,expected",
    [
        (50, 32, 1024, True, False),
        (50, 1024, 32, True, True),
        (50, 1024, 32, False, False),
        (51, 1024, 32, True, False),
        (624, 2048, 2048, False, True),
        (712, 2048, 2048, False, False),
        (712, 2048, 16384, False, True),
    ],
)
def test_only_registered_geometry_and_bias_select_thor(
    thor_selector, m, n, k, bias, expected
):
    query = KernelQuery.build(
        "gemm",
        dtype={
            "input": "bf16",
            "weight": "bf16",
            "output": "bf16",
            "bias": "bf16" if bias else None,
        },
        quant={"format": "bf16"},
        shape={"M": m, "N": n, "K": k},
        attrs={"sm110_geometry": (m, n, k, bias), "bias": bias},
    )
    assert (thor_selector.select(query).kernel_id == SM110_GEMM) == expected


def test_mismatched_geometry_fact_falls_back(thor_selector):
    query = KernelQuery.build(
        "gemm",
        dtype={"input": "bf16", "weight": "bf16", "output": "bf16", "bias": "bf16"},
        quant={"format": "bf16"},
        shape={"M": 49, "N": 1024, "K": 32},
        attrs={"sm110_geometry": (50, 1024, 32, True), "bias": True},
    )
    assert thor_selector.select(query).kernel_id == "flashinfer.gemm.bf16"


def test_stream_grad_and_rollout_are_checked_after_freezing(thor_selector, monkeypatch):
    reference = "flashinfer.gemm.bf16"
    ordinary = Selector(
        thor_selector.catalog, device="nvidia:sm110", model=ModelContext("pi05")
    )
    monkeypatch.setattr(
        "phyai.kernel.device.probe_device", lambda _: thor_selector.device
    )
    allowed = True
    probes = []

    def current_stream(device):
        probes.append(device)
        return allowed

    monkeypatch.setattr(sm110, "supports_sm110_stream", current_stream)
    layer = ReplicatedLinear(32, 1024, device="cuda", params_dtype=torch.bfloat16)
    x = torch.empty(50, 32, device="cuda", dtype=torch.bfloat16)

    def chosen(tensor):
        return resolve_linear_kernel(
            layer, tensor, M=tensor.shape[0], N=1024, K=32, bias=layer.bias
        ).kernel_id

    with kernel_selector_scope(ordinary):
        assert chosen(x) == reference
        assert chosen(x[:49]) == reference
        layer.gemm_call.freeze()
        assert not probes
    with kernel_selector_scope(thor_selector):
        assert chosen(x) == SM110_GEMM
        allowed = False
        assert chosen(x) == reference
        allowed = True
        with execution_phase("rollout"):
            assert chosen(x) == reference
        assert chosen(x.requires_grad_()) == reference
        with torch.no_grad():
            assert chosen(x) == SM110_GEMM
        layer.out_dtype = torch.float32
        assert chosen(x.detach()) == reference
        layer.out_dtype = torch.bfloat16
        misaligned = torch.empty(50 * 32 + 1, dtype=x.dtype, device=x.device)[
            1:
        ].view_as(x)
        assert chosen(misaligned) == reference
        assert len(probes) == 3


def test_weight_reload_refreshes_the_existing_gemm_after_copy():
    from phyai.weights.loader import WeightLoadSession

    layer = ReplicatedLinear(
        2, 2, bias=False, device="cpu", params_dtype=torch.bfloat16, prefix="projection"
    )
    packed = torch.empty_like(layer.weight)

    def refresh(owner):
        packed.copy_(owner.weight.t())

    layer.refresh_gemm_weights = refresh
    replacement = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)
    session = WeightLoadSession(layer)
    session.load({"projection.weight": replacement})
    session.finish(strict=True, require_all=True)
    assert torch.equal(packed, replacement.t())
