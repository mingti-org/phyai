"""Actual thin-worker RNG lifecycle, with small models and native delegation."""

from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import sys

import pytest
import torch


@pytest.fixture
def native(monkeypatch):
    pytest.importorskip("rlinf")
    pytest.importorskip("torchdata")
    pytest.importorskip("ray")
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    before = torch.get_rng_state()
    compute_before = {
        "precision": torch.get_float32_matmul_precision(),
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "mha": torch.backends.mha.get_fastpath_enabled(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
    }
    module = importlib.import_module("pi05_native_paired_stage1")
    yield module
    torch.set_rng_state(before)
    torch.set_float32_matmul_precision(compute_before["precision"])
    torch.backends.cudnn.allow_tf32 = compute_before["cudnn_tf32"]
    torch.backends.mha.set_fastpath_enabled(compute_before["mha"])
    torch.use_deterministic_algorithms(compute_before["deterministic"], warn_only=compute_before["warn_only"])


def make_worker(native, tmp_path, monkeypatch, rank=0):
    from omegaconf import OmegaConf

    tmp_path.mkdir(parents=True, exist_ok=True)

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(3, 3)

        def forward(self, *, forward_type, data):
            return self.projection(data + torch.randn_like(data)).square().mean()

    monkeypatch.setattr(native.FSDPVlaSftWorker, "model_provider_func", lambda self: Policy())
    worker = object.__new__(native.PairedNativeVlaSftWorker)
    worker._rank, worker._world_size = rank, 8
    worker.data_loader = None
    worker.cfg = OmegaConf.create(
        {
            "paired_training_rng": {
                "protocol": {"schema": "paired-training-rng.v1", "initialization_seed": 0, "training_seed": 2026},
                "output": str(tmp_path),
            }
        }
    )
    worker.model = worker.model_provider_func()
    worker.amp_context = nullcontext()
    return worker


def test_constructor_and_first_forward_are_independently_seeded(native, tmp_path, monkeypatch):
    worker = make_worker(native, tmp_path, monkeypatch, rank=3)
    torch.manual_seed(0)
    expected = torch.nn.Linear(3, 3)
    assert all(torch.equal(x, y) for x, y in zip(worker.model.parameters(), expected.parameters(), strict=True))
    torch.randn(103)
    data = torch.ones(2, 3)
    actual, _ = worker.get_train_model_output(data)
    generator = torch.Generator().manual_seed(2029)
    expected_loss = expected(data + torch.randn(data.shape, generator=generator)).square().mean()
    torch.testing.assert_close(actual, expected_loss, rtol=0, atol=0)
    second, _ = worker.get_train_model_output(data)
    expected_second = expected(data + torch.randn(data.shape, generator=generator)).square().mean()
    torch.testing.assert_close(second, expected_second, rtol=0, atol=0)


@pytest.mark.parametrize("restore_fails", [False, True])
def test_native_save_restore_delegation_keeps_actual_rng(native, tmp_path, monkeypatch, restore_fails):
    worker = make_worker(native, tmp_path, monkeypatch)
    data = torch.ones(2, 3)
    worker.get_train_model_output(data)
    checkpoint = tmp_path / "checkpoint"

    def save_parent(self, path, step=0):
        Path(path).mkdir()
        torch.save(
            {"rng": torch.get_rng_state(), "model": self.model.state_dict(), "step": step}, Path(path) / "small.pt"
        )

    def load_parent(self, path):
        if restore_fails:
            raise RuntimeError("native restore failure")
        state = torch.load(Path(path) / "small.pt", weights_only=True)
        self.model.load_state_dict(state["model"])
        from tools.ci.test_pi05_native_rng_restore import restore_small_rng

        restore_small_rng(state["rng"])

    monkeypatch.setattr(native.FSDPVlaSftWorker, "save_checkpoint", save_parent)
    monkeypatch.setattr(native.FSDPVlaSftWorker, "load_checkpoint", load_parent)
    worker.save_checkpoint(str(checkpoint), step=11)
    expected, _ = worker.get_train_model_output(data)
    resumed = make_worker(native, tmp_path / "resumed", monkeypatch)
    if restore_fails:
        with pytest.raises(RuntimeError, match="native restore failure"):
            resumed.load_checkpoint(str(checkpoint))
        # Compare fresh forward against a direct replay from the same initial RNG.
        torch.manual_seed(2026)
        expected = resumed.model(forward_type=None, data=data)
    else:
        resumed.load_checkpoint(str(checkpoint))
    actual, _ = resumed.get_train_model_output(data)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    events = [
        json.loads(line)["phase"] for line in (tmp_path / "resumed/training-rng-rank-0.jsonl").read_text().splitlines()
    ]
    assert events == ["model_construction", "fresh_training" if restore_fails else "checkpoint_restored"]


@pytest.mark.parametrize("change", ["missing", "training_seed", "world_size"])
def test_resume_contract_mismatch_fails_before_native_restore(native, tmp_path, monkeypatch, change):
    worker = make_worker(native, tmp_path, monkeypatch)
    path = worker._rng_contract_path(tmp_path)
    if change != "missing":
        contract = worker._paired_training_rng.checkpoint_contract()
        contract[change] += 1
        path.write_text(json.dumps(contract))
    monkeypatch.setattr(
        native.FSDPVlaSftWorker,
        "load_checkpoint",
        lambda *args: pytest.fail("Native restore called before contract admission"),
    )
    with pytest.raises(ValueError, match="same recorded RNG protocol"):
        worker.load_checkpoint(str(tmp_path))


def test_legacy_init_keeps_kernel_flags_and_checkpoint_schema(native, tmp_path, monkeypatch):
    worker = make_worker(native, tmp_path, monkeypatch)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    compute = importlib.import_module("pi05_matched_compute")
    monkeypatch.setattr(compute, "configure_compute", lambda *a, **k: pytest.fail("Legacy compute changed"))
    calls = []
    monkeypatch.setattr(native.FSDPVlaSftWorker, "init_worker", lambda self: calls.append("parent"))
    worker.init_worker()
    assert calls == ["parent"]
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.get_float32_matmul_precision() == "highest"
    assert not torch.backends.cudnn.allow_tf32
    assert worker._execution_contract() == worker._paired_training_rng.checkpoint_contract()
    assert not (tmp_path / "compute-rank-0.json").exists()
    assert not worker.model._forward_pre_hooks


def test_optional_compute_applies_after_parent_and_checks_first_real_forward(native, tmp_path, monkeypatch):
    worker = make_worker(native, tmp_path, monkeypatch, rank=2)
    compute = importlib.import_module("pi05_matched_compute")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    worker.cfg.paired_training_rng.compute = compute.compute_contract(deterministic_algorithms=True)
    worker.cfg.paired_training_rng.compute.cublas_workspace_config = ":4096:8"
    torch.use_deterministic_algorithms(False)
    order = []

    def parent(self):
        order.append("parent_initialized")
        assert not torch.are_deterministic_algorithms_enabled()

    monkeypatch.setattr(native.FSDPVlaSftWorker, "init_worker", parent)
    worker.init_worker()
    assert order == ["parent_initialized"]
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    assert json.loads((tmp_path / "compute-rank-2.json").read_text())["passed"]
    assert not (tmp_path / "first-compute-rank-2.json").exists()
    # Drift must be rejected by the real registered module pre-hook, before
    # running the policy; it must not silently reset the process flags.
    torch.use_deterministic_algorithms(False)
    with pytest.raises(RuntimeError, match="compute contract changed"):
        worker.get_train_model_output(torch.ones(2, 3))
    assert not torch.are_deterministic_algorithms_enabled()
    assert not json.loads((tmp_path / "first-compute-rank-2.json").read_text())["passed"]
    compute.configure_compute(worker.cfg.paired_training_rng.compute)
    worker.get_train_model_output(torch.ones(2, 3))
    assert json.loads((tmp_path / "first-compute-rank-2.json").read_text())["passed"]
    assert not worker.model._forward_pre_hooks


@pytest.mark.parametrize("change", ["none", "workspace", "compute", "legacy_saved"])
def test_compute_resume_contract_and_native_rng_restore(native, tmp_path, monkeypatch, change):
    compute = importlib.import_module("pi05_matched_compute")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    worker = make_worker(native, tmp_path / "first", monkeypatch)
    contract = compute.compute_contract(deterministic_algorithms=True)
    contract["cublas_workspace_config"] = ":4096:8"
    worker.cfg.paired_training_rng.compute = contract
    worker.get_train_model_output(torch.ones(2, 3))
    checkpoint = tmp_path / "checkpoint"
    calls = []

    def save_parent(self, directory, step=0):
        Path(directory).mkdir()
        torch.save(torch.get_rng_state(), Path(directory) / "small-rng.pt")

    def load_parent(self, directory):
        calls.append("parent_restore")
        from tools.ci.test_pi05_native_rng_restore import restore_small_rng

        restore_small_rng(torch.load(Path(directory) / "small-rng.pt", weights_only=True))

    monkeypatch.setattr(native.FSDPVlaSftWorker, "save_checkpoint", save_parent)
    monkeypatch.setattr(native.FSDPVlaSftWorker, "load_checkpoint", load_parent)
    worker.save_checkpoint(str(checkpoint), step=3)
    saved = json.loads(worker._rng_contract_path(checkpoint).read_text())
    assert saved["compute"] == dict(worker.cfg.paired_training_rng.compute)
    assert saved["cublas_workspace_config"] == ":4096:8"
    expected_rng = torch.get_rng_state().clone()
    resumed = make_worker(native, tmp_path / "resumed", monkeypatch)
    resumed.cfg.paired_training_rng.compute = contract
    if change == "workspace":
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    elif change == "compute":
        resumed.cfg.paired_training_rng.compute.float32_matmul_precision = "highest"
    elif change == "legacy_saved":
        worker._rng_contract_path(checkpoint).write_text(json.dumps(worker._paired_training_rng.checkpoint_contract()))
    if change != "none":
        with pytest.raises(ValueError, match="same recorded RNG protocol"):
            resumed.load_checkpoint(str(checkpoint))
        assert not calls
    else:
        resumed.load_checkpoint(str(checkpoint))
        resumed._paired_training_rng.before_first_training_step()
        assert calls == ["parent_restore"]
        assert torch.equal(torch.get_rng_state(), expected_rng)


@pytest.mark.parametrize("bad_environment", ["missing_workspace", "already_initialized"])
def test_entry_preflight_precedes_original_entry_import(native, tmp_path, monkeypatch, bad_environment):
    marker = tmp_path / "entry-imported"
    entry = tmp_path / "original_entry.py"
    entry.write_text(f"from pathlib import Path\nPath({str(marker)!r}).write_text('imported')\n")
    monkeypatch.setattr(sys, "argv", ["paired", str(entry)])
    monkeypatch.setenv("MATCHED_DETERMINISTIC_COMPUTE", "1")
    if bad_environment == "missing_workspace":
        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    else:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG|before CUDA initialization"):
        native.main()
    assert not marker.exists()


@pytest.mark.parametrize("inherited_workspace", [None, ":16:8"])
def test_worker_rejects_missing_or_different_inherited_workspace(native, tmp_path, monkeypatch, inherited_workspace):
    worker = make_worker(native, tmp_path, monkeypatch)
    compute = importlib.import_module("pi05_matched_compute")
    contract = compute.compute_contract(deterministic_algorithms=True)
    contract["cublas_workspace_config"] = ":4096:8"
    worker.cfg.paired_training_rng.compute = contract
    if inherited_workspace is None:
        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    else:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", inherited_workspace)
    monkeypatch.setattr(native.FSDPVlaSftWorker, "init_worker", lambda self: None)
    torch.use_deterministic_algorithms(False)
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG|differs from preflight"):
        worker.init_worker()
    assert not torch.are_deterministic_algorithms_enabled()
    assert not (tmp_path / "compute-rank-0.json").exists()
