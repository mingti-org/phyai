"""Eligibility and policy selection for the Pi0.5 projection fusion."""

from pathlib import Path

import pytest
import torch

from phyai.kernel.bootstrap import kernel_selector_scope
from phyai.kernel.ops.dense_mlp import THOR_PROJECTION
from phyai.kernel.policy import load_policy
from phyai.kernel.registry import build_catalog
from phyai.kernel.selector import Selector
from phyai.kernel.sm110 import SM110_GEMM
from phyai.kernel.types import KernelQuery, ModelContext
from phyai.layers.mlp.dense_mlp import DenseMLP
from phyai.models.pi05.projection_pi05 import ThorProjectionMLP, projection_mlp_type
from phyai.runtime.cuda_graph_manager import capture_on_stream

POLICY = (
    Path(__file__).resolve().parents[3]
    / "examples/pi05/kernel_policies/thor_bf16_fusion.yaml"
)


def selection(
    *,
    arch="sm110",
    family="pi05",
    opt_in=True,
    rows=512,
    gated=False,
    dtype="bf16",
    compatible=True,
):
    catalog = build_catalog()
    selector = Selector(
        catalog,
        load_policy(POLICY, catalog) if opt_in else None,
        device=f"nvidia:{arch}",
        model=ModelContext(family),
    )
    hidden, intermediate = (2048, 16384) if gated else (1152, 4304)
    query = KernelQuery.build(
        "dense_mlp",
        role="mlp",
        shape={"tokens": rows, "hidden": hidden, "intermediate": intermediate},
        dtype={"input": dtype, "weight": dtype, "bias": None if gated else dtype},
        attrs={
            "activation": "gelu",
            "gated": gated,
            "bias": not gated,
            "compatible": compatible,
        },
    )
    return selector, selector.select(query, prefer=("torch.dense_mlp",)).kernel_id


@pytest.mark.parametrize(
    "rows,gated", [(512, False), (528, True), (560, True), (624, True), (712, True)]
)
def test_thor_policy_enables_only_supported_projections(rows, gated):
    selector, kernel = selection(rows=rows, gated=gated)
    assert kernel == THOR_PROJECTION
    with kernel_selector_scope(selector):
        assert projection_mlp_type() is ThorProjectionMLP
        with capture_on_stream(torch.cuda.Stream()):
            assert projection_mlp_type() is DenseMLP


@pytest.mark.parametrize(
    "case",
    [
        {"arch": "sm90"},
        {"family": "other"},
        {"opt_in": False},
        {"rows": 768},
        {"dtype": "fp32"},
        {"compatible": False},
    ],
)
def test_ineligible_projection_keeps_composed_mlp(case):
    selector, kernel = selection(**case)
    assert kernel == "torch.dense_mlp"
    if "arch" in case or "family" in case or "opt_in" in case:
        with kernel_selector_scope(selector):
            assert projection_mlp_type() is DenseMLP


def test_eager_green_stream_falls_back_without_capture_override(monkeypatch, fake_mesh):
    from types import SimpleNamespace

    from cuda.bindings import driver as cu
    from phyai.models.pi05 import projection_pi05

    fake_mesh()
    selector, _ = selection()
    stream = torch.cuda.Stream()
    status, context = cu.CUresult.CUDA_SUCCESS, 0

    def query_current_stream(handle):
        assert handle == stream.cuda_stream
        return status, context

    monkeypatch.setattr(cu, "cuStreamGetGreenCtx", query_current_stream)
    selected = []

    def capture_selection(op, *, attrs, **kwargs):
        selected.append(attrs["compatible"])
        return SimpleNamespace(execute=lambda layer, x: x)

    monkeypatch.setattr(projection_pi05, "select", capture_selection)
    with kernel_selector_scope(selector), torch.cuda.stream(stream), torch.no_grad():
        mlp_type = projection_mlp_type()
        assert mlp_type is ThorProjectionMLP
        layer = mlp_type(
            8,
            16,
            gated=False,
            activation="gelu",
            bias=True,
            device="cuda",
            params_dtype=torch.bfloat16,
        )
        x = torch.zeros(1, 8, dtype=torch.bfloat16, device="cuda")
        layer(x)
        context = 1
        assert projection_mlp_type() is DenseMLP
        layer(x)
        status, context = cu.CUresult.CUDA_ERROR_INVALID_HANDLE, 0
        assert projection_mlp_type() is DenseMLP
        layer(x)
    assert selected == [True, False, False]


@pytest.mark.parametrize(
    "policy_file,mlp,expert_warmup",
    [
        ("thor_bf16.yaml", ThorProjectionMLP, True),
        ("thor_bf16_gemm.yaml", DenseMLP, True),
        ("thor_bf16_fusion.yaml", ThorProjectionMLP, False),
    ],
)
def test_thor_policy_graph_streams(policy_file, mlp, expert_warmup):
    from phyai.models.pi05.model_runner_pi05 import _inference_graph

    catalog = build_catalog()
    selector = Selector(
        catalog,
        load_policy(POLICY.with_name(policy_file), catalog),
        device="nvidia:sm110",
        model=ModelContext("pi05"),
    )
    device = torch.device("cuda")
    with kernel_selector_scope(selector):
        assert projection_mlp_type() is mlp
        assert _inference_graph(device, SM110_GEMM, THOR_PROJECTION).use_warmup_stream
        assert _inference_graph(device, SM110_GEMM).use_warmup_stream == expert_warmup
        with capture_on_stream(torch.cuda.Stream()):
            assert not _inference_graph(
                device, SM110_GEMM, THOR_PROJECTION
            ).use_warmup_stream
