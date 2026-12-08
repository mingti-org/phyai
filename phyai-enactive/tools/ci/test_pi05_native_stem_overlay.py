"""Actual pinned forward parity and fail-closed corrected-reference admission."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from tools.ci import pi05_native_stem_overlay as overlay


@pytest.fixture
def config():
    return {
        "actor": {
            "model": {"model_type": "openpi_rlinf", "precision": None},
            "fsdp_config": {
                "strategy": "fsdp",
                "sharding_strategy": "no_shard",
                "use_orig_params": False,
                "amp_autocast": {"enabled": False},
                "mixed_precision": {"param_dtype": None, "reduce_dtype": None, "buffer_dtype": None},
            },
        }
    }


@pytest.fixture
def contract(tmp_path, config):
    rlinf = pytest.importorskip("rlinf")
    return overlay.prepare_overlay(Path(rlinf.__file__).resolve().parent.parent, tmp_path, config)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model(module):
    # Execute the real pinned forward, with a tiny token sequence and identity encoder.
    image = object.__new__(module.SigLIPViT)
    torch.nn.Module.__init__(image)
    image.stem = torch.nn.Conv2d(3, 1152, 14, stride=14)
    image.pos_embedding = torch.nn.Parameter(torch.randn(1, 4, 1152))
    image.encoder = torch.nn.Identity()
    image.pool_type, image.dtype_mm, image.head = "none", torch.bfloat16, None
    return image


def test_real_forward_values_gradients_and_module_boundary(contract, config, monkeypatch):
    original = load(overlay.MODULE + "_original_test", contract["base_source"])
    corrected = load(overlay.MODULE, contract["overlay_source"])
    monkeypatch.setitem(sys.modules, overlay.MODULE, corrected)
    torch.manual_seed(42)
    before, after = model(original), model(corrected)
    after.load_state_dict(before.state_dict())
    calls = [0, 0]

    def observed(index):
        def hook(*_):
            calls[index] += 1

        return hook

    before.stem.register_forward_pre_hook(observed(0))
    after.stem.register_forward_pre_hook(observed(1))
    value = torch.randn(2, 28, 28, 3)
    left, right = value.clone().requires_grad_(), value.clone().requires_grad_()
    x, y = before(left)[0], after(right)[0]
    assert torch.equal(x, y)
    x.float().square().mean().backward()
    y.float().square().mean().backward()
    assert calls == [0, 1]
    assert torch.equal(left.grad, right.grad)
    for name, parameter in before.named_parameters():
        assert torch.equal(parameter.grad, dict(after.named_parameters())[name].grad), name
    report = overlay.verify_model(SimpleNamespace(img=after), contract, config)
    assert report["stem_parameter_numel"] == 678528
    assert report["actual_forward_source"] == contract["overlay_source"]
    with pytest.raises(RuntimeError, match="owner/forward"):
        overlay.verify_model(SimpleNamespace(img=before), contract, config)
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(RuntimeError, match="autocast"):
        overlay.verify_model(SimpleNamespace(img=after), contract, config)
    after.stem.to(torch.bfloat16)
    with pytest.raises(ValueError, match="geometry/precision"):
        overlay.verify_model(SimpleNamespace(img=after), contract, config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("sharding_strategy", "full_shard"),
        ("use_orig_params", True),
        ("strategy", "fsdp2"),
        ("amp_autocast", {"enabled": True}),
        ("mixed_precision", {"param_dtype": "bfloat16"}),
    ],
)
def test_unsupported_precision_and_wrap_rejected(config, field, value):
    config["actor"]["fsdp_config"][field] = value
    with pytest.raises(ValueError, match="NO_SHARD"):
        overlay.validate_config(config)


def test_contract_rejects_extra_source_edits_even_with_updated_hash(contract):
    original = Path(contract["base_source"]).read_bytes()
    overlay.verify_contract(contract)
    path = Path(contract["overlay_source"])
    path.write_text(path.read_text() + "\n# extra mutation\n")
    contract["overlay_sha256"] = overlay.sha256(path)
    with pytest.raises(ValueError, match="Only the exact"):
        overlay.verify_contract(contract)
    assert Path(contract["base_source"]).read_bytes() == original


def test_import_scope_idempotency_and_early_original_rejection(contract, config, monkeypatch):
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.delitem(sys.modules, overlay.MODULE, raising=False)
    overlay.install_overlay(contract, config)
    first = sys.meta_path[0]
    assert first.find_spec("unrelated.module") is None
    assert first.find_spec(overlay.MODULE).origin == contract["overlay_source"]
    overlay.install_overlay(contract, config)
    assert sys.meta_path[0] is first
    monkeypatch.setitem(sys.modules, overlay.MODULE, SimpleNamespace(__file__=contract["base_source"]))
    with pytest.raises(RuntimeError, match="already imported"):
        overlay.install_overlay(contract, config)


def test_resume_identity_uses_content_not_run_paths(contract, config, tmp_path):
    other = tmp_path / "second"
    other.mkdir()
    second = overlay.prepare_overlay(Path(contract["base_source"]).parents[5], other, config)
    assert overlay.resume_identity(contract) == overlay.resume_identity(second)


def test_runtime_guard_checks_actual_call_and_preserves_output(contract, config, tmp_path, monkeypatch):
    corrected = load(overlay.MODULE, contract["overlay_source"])
    image = model(corrected)
    stem = image.stem
    image.stem = SimpleWrapper(stem)
    monkeypatch.setattr(overlay, "verify_model", lambda *args, **kwargs: {"passed": True})
    receipt = tmp_path / "execution.json"
    handle = overlay.observe_execution(SimpleNamespace(img=image), contract, config, receipt)
    value = torch.randn(1, 3, 28, 28)
    expected = torch.nn.functional.conv2d(value, stem.weight, stem.bias, stride=14)
    assert torch.equal(stem(value), expected)
    assert '"execution_verified": true' in receipt.read_text()
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(RuntimeError, match="execution"):
        stem(value)
    with pytest.raises(RuntimeError, match="execution"):
        stem(value.bfloat16())
    handle.remove()


class SimpleWrapper(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module


def test_actual_fsdp_image_owner_is_unwrapped_before_class_admission(contract, config, monkeypatch):
    from torch.distributed.fsdp import FullyShardedDataParallel, MixedPrecision

    corrected = load(overlay.MODULE, contract["overlay_source"])
    monkeypatch.setitem(sys.modules, overlay.MODULE, corrected)
    image = model(corrected)

    def structural_wrapper(child):
        # Actual FSDP owner/accessor semantics, without claiming GPU collectives.
        wrapper = object.__new__(FullyShardedDataParallel)
        torch.nn.Module.__init__(wrapper)
        wrapper._fsdp_wrapped_module = child
        wrapper.mixed_precision = MixedPrecision()
        return wrapper

    image.stem = structural_wrapper(image.stem)
    owner = SimpleNamespace(img=structural_wrapper(image))
    result = overlay.verify_model(owner, contract, config, wrapped=True)
    assert result["independent_fsdp_stem_verified"]
    assert result["actual_image_class"] == "SigLIPViT"
    owner.img._fsdp_wrapped_module = torch.nn.Identity()
    with pytest.raises(RuntimeError, match="owner/forward"):
        overlay.verify_model(owner, contract, config, wrapped=True)
