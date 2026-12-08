"""Compare CI clip layouts with manually packed reference gradients and Adam."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import torch

from tools.ci.flat_clip_contract import FlatClipContract, FlatClipStrategy


def _flat(values, names, shapes):
    parameter = torch.nn.Parameter(values.clone())
    parameter._fqns = names
    parameter._shapes = [torch.Size(shape) for shape in shapes]
    parameter._numels = [torch.Size(shape).numel() for shape in shapes]
    return parameter


def _fixture():
    # Reference order is a.T + missing, c + d, b.T, entirely_missing.
    # Candidate physical ownership is b + a, d + c, and separate absent tensors.
    a = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 16
    b = torch.arange(6, dtype=torch.float32).reshape(3, 2) / 8 - 0.5
    c = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2) / 8
    d = torch.tensor([0.25, -0.25], dtype=torch.bfloat16)
    fp32 = _flat(torch.cat([b.flatten(), a.flatten()]), ["b", "a"], [(3, 2), (2, 3)])
    bf16 = _flat(torch.cat([d, c.flatten()]), ["d", "c"], [(2,), (2, 2)])
    missing = torch.nn.Parameter(torch.tensor([0.5, 0.75, 1.0]))
    entirely_missing = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    extra = torch.nn.Parameter(torch.tensor([3.0]))
    parameters = [fp32, bf16, missing, entirely_missing, extra]
    names = [
        "model._fsdp_wrapped_module._flat_param",
        "model.low._flat_param",
        "model.missing",
        "model.entirely_missing",
        "model.extra",
    ]
    model = SimpleNamespace(named_parameters=lambda: iter(zip(names, parameters)))
    contract = {
        "version": 1,
        "groups": [
            {
                "dtype": "torch.float32",
                "numel": 9,
                "pieces": [{"name": "a", "shape": [2, 3], "permute": [1, 0]}, {"name": "missing", "shape": [3]}],
            },
            {
                "dtype": "torch.bfloat16",
                "numel": 6,
                "pieces": [{"name": "low.c", "shape": [2, 2]}, {"name": "low.d", "shape": [2]}],
            },
            {"dtype": "torch.float32", "numel": 6, "pieces": [{"name": "b", "shape": [3, 2], "permute": [1, 0]}]},
            {"dtype": "torch.float32", "numel": 2, "pieces": [{"name": "entirely_missing", "shape": [2]}]},
        ],
        "inactive_extras": ["extra"],
    }
    reference = [
        torch.nn.Parameter(torch.cat([a.T.flatten(), missing.detach()])),
        torch.nn.Parameter(torch.cat([c.flatten(), d])),
        torch.nn.Parameter(b.T.flatten()),
        torch.nn.Parameter(entirely_missing.detach().clone()),
    ]
    return model, contract, parameters, reference


def _candidate_values(values):
    return {
        "a": values[0][6:].reshape(2, 3),
        "b": values[0][:6].reshape(3, 2),
        "c": values[1][2:].reshape(2, 2),
        "d": values[1][:2],
    }


def _reference_values(values):
    return {
        "a": values[0][:6].reshape(3, 2).T,
        "b": values[2].reshape(2, 3).T,
        "c": values[1][:4].reshape(2, 2),
        "d": values[1][4:],
    }


def _equal_values(candidate, reference):
    actual, expected = _candidate_values(candidate), _reference_values(reference)
    assert actual.keys() == expected.keys()
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("norm_type", [2.0, float("inf")])
def test_reference_layout_preserves_clip_active_adam_and_absent_gradients(norm_type, monkeypatch):
    model, contract, candidate, reference = _fixture()
    clip = FlatClipContract(model, contract)
    optimizer = torch.optim.AdamW(candidate, lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, foreach=False)
    ref_optimizer = torch.optim.AdamW(reference, lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, foreach=False)
    inactive_initial = [p.detach().clone() for p in candidate[2:]]
    original_clip = torch.nn.utils.clip_grad_norm_
    observed_groups = []

    def observe(parameters, *args, **kwargs):
        values = list(parameters)
        observed_groups.append([p.grad.detach().clone() for p in values])
        return original_clip(values, *args, **kwargs)

    for step in range(4):
        ga = (torch.arange(6, dtype=torch.float32).reshape(2, 3) + 1 + step) / 7
        gb = (torch.arange(6, dtype=torch.float32).reshape(3, 2) - 4 - step) / 9
        gc = torch.tensor([[0.5, -1.0], [0.25, 2.0]], dtype=torch.bfloat16) * (step + 1)
        gd = torch.tensor([-0.75, 0.5], dtype=torch.bfloat16) * (step + 1)
        candidate[0].grad = torch.cat([gb.flatten(), ga.flatten()])
        candidate[1].grad = torch.cat([gd, gc.flatten()])
        reference[0].grad = torch.cat([ga.T.flatten(), torch.zeros(3)])
        reference[1].grad = torch.cat([gc.flatten(), gd])
        reference[2].grad = gb.T.flatten()
        expected_packs = [p.grad.clone() for p in reference[:3]]
        with monkeypatch.context() as patch:
            patch.setattr(torch.nn.utils, "clip_grad_norm_", observe)
            actual_norm = clip.clip_(0.7, norm_type)
        # Hand-created reference groups, never generated by the implementation.
        expected_norm = original_clip(reference, 0.7, norm_type)
        torch.testing.assert_close(actual_norm, expected_norm, rtol=0, atol=0)
        assert len(observed_groups[-1]) == 3  # Entirely absent group omitted.
        for actual, expected in zip(observed_groups[-1], expected_packs, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        _equal_values([p.grad for p in candidate[:2]], [p.grad for p in reference[:3]])
        for optim in (optimizer, ref_optimizer):
            optim.param_groups[0]["lr"] = 0.0 if step == 0 else 0.01
            optim.step()
        _equal_values(candidate[:2], reference[:3])
        for field in ("exp_avg", "exp_avg_sq"):
            _equal_values(
                [optimizer.state[p][field] for p in candidate[:2]],
                [ref_optimizer.state[p][field] for p in reference[:3]],
            )
        for parameter, initial in zip(candidate[2:], inactive_initial, strict=True):
            assert parameter.grad is None and parameter not in optimizer.state
            torch.testing.assert_close(parameter, initial, rtol=0, atol=0)
        assert all(float(optimizer.state[p]["step"]) == step + 1 for p in candidate[:2])


def test_excluded_gradient_fails_before_any_mutation():
    model, contract, parameters, _ = _fixture()
    clip = FlatClipContract(model, contract)
    for p in parameters:
        p.grad = torch.ones_like(p)
    before = [p.grad.clone() for p in parameters]
    with pytest.raises(RuntimeError, match="excluded clip parameter acquired"):
        clip.clip_(0.1)
    for actual, expected in zip(parameters, before, strict=True):
        torch.testing.assert_close(actual.grad, expected, rtol=0, atol=0)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "shape", "dtype", "permute", "size", "extra_overlap"])
def test_invalid_layout_rejected(defect):
    model, original, _, _ = _fixture()
    contract = deepcopy(original)
    piece = contract["groups"][0]["pieces"][0]
    if defect == "missing":
        piece["name"] = "absent"
    elif defect == "duplicate":
        contract["groups"][0]["pieces"].append(deepcopy(piece))
    elif defect == "shape":
        piece["shape"] = [6]
    elif defect == "dtype":
        contract["groups"][0]["dtype"] = "torch.bfloat16"
    elif defect == "permute":
        piece["permute"] = [0, 0]
    elif defect == "size":
        contract["groups"][0]["numel"] += 1
    else:
        contract["inactive_extras"].append("a")
    with pytest.raises(ValueError):
        FlatClipContract(model, contract)


def test_strategy_retains_delegate_and_does_not_invoke_previous_clip():
    model, contract, parameters, _ = _fixture()
    parameters[0].grad = torch.ones_like(parameters[0])
    delegate = SimpleNamespace(
        cfg=SimpleNamespace(optim=SimpleNamespace(clip_grad=0.1)),
        marker=object(),
        clip_grad_norm_=lambda **kwargs: pytest.fail("old clip invoked"),
    )
    strategy = FlatClipStrategy(delegate, model, contract)
    assert strategy.marker is delegate.marker
    assert isinstance(strategy.clip_grad_norm_(model), float)
    assert parameters[2].grad is None


@pytest.mark.parametrize("layout", ["vision_weight", "vision_bias", "mlp_gate_up", "mlp_down"])
def test_reference_mapper_preserves_manual_scalar_traversal(layout, monkeypatch):
    pytest.importorskip("rlinf")
    from tools.ci.pi05_reference_clip import canonical_pieces

    vision = "understander.model.vision_tower.vision_model.encoder.layers.0.self_attn."
    mlp = "understander.model.language_model.layers.0.mlp."
    if layout.startswith("vision"):
        bias = layout.endswith("bias")
        source_name = "img.encoder.layers.0.attn.in_proj_" + ("bias" if bias else "weight")
        shape = (6,) if bias else (6, 2)
        source = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape) + 0.25
        suffix = ".bias" if bias else ".weight"
        manual = {
            vision + name + suffix: value.clone()
            for name, value in zip(("q_proj", "k_proj", "v_proj"), source.chunk(3), strict=True)
        }
    elif layout == "mlp_gate_up":
        source_name = "llm.layers.0.mlps.0.w_gating"
        source = torch.arange(30, dtype=torch.float32).reshape(2, 3, 5) + 0.25
        manual = {mlp + "gate_proj.weight": source[0].T.contiguous(), mlp + "up_proj.weight": source[1].T.contiguous()}
    else:
        source_name = "llm.layers.0.mlps.0.w_linear"
        source = torch.arange(15, dtype=torch.float32).reshape(5, 3) + 0.25
        manual = {mlp + "down_proj.weight": source.T.contiguous()}
    parameters = {name: torch.nn.Parameter(torch.zeros_like(value)) for name, value in manual.items()}
    for name, parameter in parameters.items():
        parameter.grad = manual[name].clone()
    pieces = canonical_pieces(source_name, source.shape, torch.float32)
    assert {piece["name"] for piece in pieces} == parameters.keys()
    clip = FlatClipContract(
        SimpleNamespace(named_parameters=lambda: iter(parameters.items())),
        {"version": 1, "groups": [{"dtype": "torch.float32", "numel": source.numel(), "pieces": pieces}]},
    )
    original = torch.nn.utils.clip_grad_norm_
    reference = SimpleNamespace(grad=source.flatten().clone())
    expected_norm = original([reference], 0.1)
    captured = []

    def observe(values, *args, **kwargs):
        values = list(values)
        captured.append(values[0].grad.clone())
        return original(values, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", observe)
    actual_norm = clip.clip_(0.1)
    torch.testing.assert_close(captured[0], source.flatten(), rtol=0, atol=0)
    torch.testing.assert_close(actual_norm, expected_norm, rtol=0, atol=0)
    if layout.startswith("vision"):
        expected = dict(zip(manual, reference.grad.reshape(source.shape).chunk(3), strict=True))
    elif layout == "mlp_gate_up":
        expected = {
            mlp + "gate_proj.weight": reference.grad.reshape(2, 3, 5)[0].T,
            mlp + "up_proj.weight": reference.grad.reshape(2, 3, 5)[1].T,
        }
    else:
        expected = {mlp + "down_proj.weight": reference.grad.reshape(5, 3).T}
    for name, parameter in parameters.items():
        torch.testing.assert_close(parameter.grad, expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("configured", [False, True])
def test_actual_worker_resume_contract_preserves_legacy_and_rejects_changed_layout(tmp_path, monkeypatch, configured):
    pytest.importorskip("rlinf")
    from omegaconf import OmegaConf
    from tools.ci.pi05_maniskill_stage1 import EnactiveVlaSftWorker, FSDPVlaSftWorker

    worker = object.__new__(EnactiveVlaSftWorker)
    settings = {"fsdp_wrap_strategy": "precision_leaf"}
    if configured:
        settings.update(clip_layout_contract="/unused/layout.json", clip_layout_contract_sha256="a" * 64)
    worker.cfg = OmegaConf.create({"enactive_sft": settings})
    worker.model = SimpleNamespace(module=SimpleNamespace())
    receipt = worker._fsdp_wrap_contract()
    if configured:
        assert receipt["clip_layout_contract_sha256"] == "a" * 64
    else:
        assert receipt == {"strategy": "precision_leaf", "checkpoint_format": "dcp"}
    path = tmp_path / "enactive-fsdp-wrap.json"
    path.write_text(json.dumps(receipt))
    restored = []
    monkeypatch.setattr(FSDPVlaSftWorker, "load_checkpoint", lambda self, directory: restored.append(directory))
    worker.load_checkpoint(str(tmp_path))
    assert restored == [str(tmp_path)]
    # Enabling a layout on an old checkpoint, or changing an existing digest,
    # must fail before calling the upstream state loader.
    worker.cfg.enactive_sft.clip_layout_contract = "/unused/changed.json"
    worker.cfg.enactive_sft.clip_layout_contract_sha256 = "b" * 64
    with pytest.raises(ValueError, match="same FSDP wrap contract"):
        worker.load_checkpoint(str(tmp_path))
    assert restored == [str(tmp_path)]
