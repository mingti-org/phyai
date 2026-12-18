"""MoE kernel registration and capability checks."""

from __future__ import annotations

import pytest
from phyai.kernel.ops import moe as moe_ops
from phyai.kernel.types import Arch, KernelQuery
from phyai.kernel.ops.moe import MOE, CUTLASS_MOE_ARCHES
from phyai.kernel.registry import Catalog, build_catalog
from phyai.kernel.selector import Selector, NoKernelError

KERNEL_ID = "flashinfer.moe.cutlass_fused_moe"
ILUVATAR_KERNEL_ID = "iluvatar.moe.ixmm_fused_moe"

#: Facts that satisfy the declared capability exactly.
SUPPORTED = {
    "dtype": {"input": "bf16", "weight": "bf16"},
    "shape": {"tokens": 8, "hidden": 64},
    "attrs": {"activation": "swiglu"},
}


@pytest.fixture(scope="module")
def catalog():
    return build_catalog()


def moe_query(**overrides):
    facts = {key: dict(value) for key, value in SUPPORTED.items()}
    facts.update(overrides)
    return KernelQuery.build("moe", **facts)


def thor_selector(catalog):
    """Select kernels for an SM110 device."""
    return Selector(catalog, device="nvidia:sm110")


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #


def test_moe_is_registered_and_discoverable(catalog):
    assert catalog.op("moe") is MOE
    assert [impl.kernel_id for impl in catalog.impls("moe")] == [
        KERNEL_ID,
        ILUVATAR_KERNEL_ID,
    ]
    assert catalog.backends("moe") == ("flashinfer", "iluvatar")


def test_moe_declares_no_reference_path(catalog):
    assert catalog.op("moe").requires_reference is False


def test_moe_has_no_reference_row(catalog):
    assert all(not impl.reference for impl in catalog.impls("moe"))


def test_moe_registration_stands_alone():
    """The hook must work on a fresh catalog, not rely on import order."""
    fresh = Catalog()
    moe_ops.register(fresh)
    assert fresh.op("moe") is MOE
    assert fresh.get(KERNEL_ID).op == "moe"


def test_moe_is_not_reported_as_a_coverage_gap(catalog):
    """No reference is required, so its absence is not a gap."""
    assert "moe" not in catalog.coverage_gaps()


# --------------------------------------------------------------------------- #
# Capability: selection succeeds where the contract holds
# --------------------------------------------------------------------------- #


def test_selector_chooses_the_flashinfer_impl(catalog):
    assert thor_selector(catalog).select(moe_query()).kernel_id == KERNEL_ID


def test_thor_is_a_declared_architecture():
    assert "sm110" in CUTLASS_MOE_ARCHES


def test_declared_architectures_convert_to_the_kernel_dispatch_keys():
    """FlashInfer keys its module table on ``f"{major * 10 + minor}"``.

    A mistyped name would still parse and would register an entry no
    device can ever match, so the conversion is pinned to the accepted
    key set rather than trusted to the spelling.
    """
    keys = {
        f"{arch.major * 10 + arch.minor}"
        for arch in (Arch.parse(name) for name in CUTLASS_MOE_ARCHES)
    }
    assert keys == {"89", "90", "100", "103", "107", "110", "120", "121"}


@pytest.mark.parametrize("arch", sorted(CUTLASS_MOE_ARCHES))
def test_every_declared_architecture_is_selectable(catalog, arch):
    selector = Selector(catalog, device=f"nvidia:{arch}")
    assert selector.select(moe_query()).kernel_id == KERNEL_ID


# --------------------------------------------------------------------------- #
# Capability: every violation fails at selection, never deeper
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("arch", ["sm80", "sm87", "sm101", "sm130"])
def test_unsupported_architecture_fails_at_selection(catalog, arch):
    selector = Selector(catalog, device=f"nvidia:{arch}")
    with pytest.raises(NoKernelError, match="moe"):
        selector.select(moe_query())


@pytest.mark.parametrize("activation_dtype", ["fp16", "fp32"])
def test_non_bf16_activation_fails_at_selection(catalog, activation_dtype):
    selector = thor_selector(catalog)
    with pytest.raises(NoKernelError, match="moe"):
        selector.select(moe_query(dtype={"input": activation_dtype, "weight": "bf16"}))


def test_non_bf16_expert_weights_fail_at_selection(catalog):
    selector = thor_selector(catalog)
    with pytest.raises(NoKernelError, match="moe"):
        selector.select(moe_query(dtype={"input": "bf16", "weight": "fp16"}))


def test_non_nvidia_device_fails_at_selection(catalog):
    selector = Selector(catalog, device="amd:gfx942")
    with pytest.raises(NoKernelError, match="moe"):
        selector.select(moe_query())


def test_unsupported_activation_fails_at_selection(catalog):
    selector = thor_selector(catalog)
    with pytest.raises(NoKernelError, match="moe"):
        selector.select(moe_query(attrs={"activation": "gelu"}))


def test_absent_flashinfer_fails_at_selection(catalog, monkeypatch):
    """There is no fallback, so a missing dependency is an explicit error."""
    import phyai.kernel.selector as selector_module

    monkeypatch.setattr(
        selector_module,
        "library_facts",
        lambda names: {name: False for name in names},
    )
    selector = thor_selector(catalog)
    with pytest.raises(NoKernelError, match="moe"):
        selector.select(moe_query())


def test_failure_reports_the_rejected_candidate(catalog):
    """The trace names the row that was considered and why it was refused."""
    selector = thor_selector(catalog)
    with pytest.raises(NoKernelError) as excinfo:
        selector.select(moe_query(dtype={"input": "fp32", "weight": "fp32"}))
    message = str(excinfo.value)
    assert "no kernel can handle" in message
    assert KERNEL_ID in message


# --------------------------------------------------------------------------- #
# Iluvatar ixmm MoE capability & numerical verification
# --------------------------------------------------------------------------- #


def _can_run_iluvatar_ixmm_moe() -> bool:
    import torch
    from phyai.kernel.device import probe_device
    from phyai.kernel.library import library_available

    return (
        torch.cuda.is_available()
        and probe_device("cuda").vendor == "iluvatar"
        and library_available("ixmm")
    )


def test_selector_chooses_iluvatar_ixmm_moe(catalog, monkeypatch):
    import phyai.kernel.selector as selector_module

    monkeypatch.setattr(
        selector_module,
        "library_facts",
        lambda names: {
            f"lib.{name}": name in {"phyai_kernel", "ixmm"} for name in names
        },
    )
    selector = Selector(catalog, device="iluvatar:iluvatar-gpu")
    assert selector.select(moe_query()).kernel_id == ILUVATAR_KERNEL_ID
    assert (
        selector.select(moe_query(dtype={"input": "fp16", "weight": "fp16"})).kernel_id
        == ILUVATAR_KERNEL_ID
    )


def test_iluvatar_ixmm_moe_rejects_mismatched_dtypes(catalog, monkeypatch):
    import phyai.kernel.selector as selector_module

    monkeypatch.setattr(
        selector_module,
        "library_facts",
        lambda names: {
            f"lib.{name}": name in {"phyai_kernel", "ixmm"} for name in names
        },
    )
    selector = Selector(catalog, device="iluvatar:iluvatar-gpu")
    with pytest.raises(NoKernelError, match="moe"):
        selector.select(moe_query(dtype={"input": "bf16", "weight": "fp16"}))


@pytest.mark.skipif(
    not _can_run_iluvatar_ixmm_moe(),
    reason="Iluvatar ixmm MoE numerical tests require an Iluvatar GPU and ixmm.",
)
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_iluvatar_ixmm_moe_matches_reference_and_cuda_graph(catalog, dtype):
    import torch
    import torch.nn.functional as F
    from phyai.runtime.cuda_graph_manager import CudaGraph

    torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
    torch.manual_seed(73)
    num_tokens, top_k, num_experts, hidden_size, intermediate_size = 32, 4, 32, 768, 512

    x = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch_dtype)
    logits = torch.randn(num_tokens, num_experts, device="cuda", dtype=torch.float32)
    weights, experts = torch.topk(logits.sigmoid(), top_k, dim=-1)
    weights = (weights / weights.sum(dim=-1, keepdim=True)).to(torch_dtype)
    fc1_w = (
        torch.randn(
            num_experts,
            2 * intermediate_size,
            hidden_size,
            device="cuda",
            dtype=torch_dtype,
        )
        * 0.02
    )
    fc2_w = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            device="cuda",
            dtype=torch_dtype,
        )
        * 0.02
    )

    selector = Selector(catalog, device="cuda")
    selection = selector.select(
        moe_query(
            dtype={"input": dtype, "weight": dtype},
            shape={"tokens": num_tokens, "hidden": hidden_size},
        )
    )
    assert selection.kernel_id == ILUVATAR_KERNEL_ID

    actual = selection.execute(x, experts, weights, fc1_w, fc2_w, tp_size=1, tp_rank=0)

    ref = torch.zeros(num_tokens, hidden_size, device="cuda", dtype=torch.float32)
    for t in range(num_tokens):
        for k in range(top_k):
            e = int(experts[t, k].item())
            h1 = x[t].float() @ fc1_w[e].float().t()
            up, gate = h1.chunk(2, dim=-1)
            ref[t] += weights[t, k].float() * (
                (F.silu(gate) * up) @ fc2_w[e].float().t()
            )
    atol = 2e-2 if torch_dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(actual.float(), ref, atol=atol, rtol=2e-2)

    def forward(x_in, exp_in, w_in):
        return selection.execute(x_in, exp_in, w_in, fc1_w, fc2_w, tp_size=1, tp_rank=0)

    graph = CudaGraph()
    graph.capture(forward, {"x_in": x, "exp_in": experts, "w_in": weights})

    # Replay with brand-new tokens and routing choices.
    x2 = torch.randn_like(x)
    logits2 = torch.randn_like(logits)
    w2, e2 = torch.topk(logits2.sigmoid(), top_k, dim=-1)
    w2 = (w2 / w2.sum(dim=-1, keepdim=True)).to(torch_dtype)
    replayed = graph.replay({"x_in": x2, "exp_in": e2, "w_in": w2}).clone()
    expected2 = forward(x2, e2, w2)
    torch.testing.assert_close(replayed, expected2, atol=1e-5, rtol=1e-5)
