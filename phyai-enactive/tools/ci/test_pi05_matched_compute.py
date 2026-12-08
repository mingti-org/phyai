"""Matched CI owns arithmetic settings after construction, without recasting models."""

import json
import subprocess
import sys

import pytest
import torch

from tools.ci.pi05_matched_compute import (
    compute_contract,
    compute_state,
    configure_compute,
    observe_first_forward,
    prepare_compute_environment,
    verify_compute,
)


@pytest.fixture(autouse=True)
def restore_arithmetic():
    precision = torch.get_float32_matmul_precision()
    cudnn = torch.backends.cudnn.allow_tf32
    mha = torch.backends.mha.get_fastpath_enabled()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    yield
    torch.set_float32_matmul_precision(precision)
    torch.backends.cudnn.allow_tf32 = cudnn
    torch.backends.mha.set_fastpath_enabled(mha)
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


@pytest.mark.parametrize("initial", [True, False])
def test_default_preserves_deterministic_state_without_setter(initial, monkeypatch):
    torch.use_deterministic_algorithms(initial, warn_only=True)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("preserve must not call deterministic setter")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "use_deterministic_algorithms", forbidden)
        contract = compute_contract()
        assert "deterministic_algorithms" not in contract
        assert not prepare_compute_environment(contract)["required"]
        configure_compute(contract)
        assert torch.are_deterministic_algorithms_enabled() is initial
        assert torch.is_deterministic_algorithms_warn_only_enabled()


@pytest.mark.parametrize("invalid", [0, 1, "true", "preserve"])
def test_deterministic_contract_requires_strict_boolean(invalid):
    with pytest.raises(ValueError, match="boolean"):
        compute_contract(deterministic_algorithms=invalid)
    contract = {**compute_contract(), "deterministic_algorithms": invalid}
    for operation in (prepare_compute_environment, configure_compute, verify_compute):
        with pytest.raises(ValueError, match="boolean"):
            operation(contract)


@pytest.mark.parametrize("workspace", [None, "", ":4096:4"])
def test_missing_workspace_fails_before_any_compute_mutation(workspace, monkeypatch):
    if workspace is None:
        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    else:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", workspace)
    contract = compute_contract("highest", deterministic_algorithms=True)
    before = compute_state()
    for operation in (prepare_compute_environment, configure_compute):
        with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
            operation(contract)
    assert compute_state() == before


def test_deterministic_preflight_rejects_late_cuda_initialization(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="before CUDA initialization"):
        prepare_compute_environment(compute_contract(deterministic_algorithms=True))


@pytest.mark.parametrize("workspace", [":4096:8", ":16:8"])
def test_explicit_determinism_rejects_warn_only_or_environment_drift(tmp_path, monkeypatch, workspace):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", workspace)
    contract = compute_contract(deterministic_algorithms=True)
    assert prepare_compute_environment(contract)["CUBLAS_WORKSPACE_CONFIG"] == workspace
    configure_compute(contract)
    model = torch.nn.Linear(2, 1)
    calls = []
    model.register_forward_hook(lambda *_: calls.append(True))
    receipt = tmp_path / "forward.json"
    observe_first_forward(model, contract, path=receipt)
    torch.use_deterministic_algorithms(True, warn_only=True)
    with pytest.raises(RuntimeError, match="deterministic_warn_only"):
        model(torch.ones(1, 2))
    assert not calls and not json.loads(receipt.read_text())["passed"]
    torch.use_deterministic_algorithms(True, warn_only=False)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    with pytest.raises(RuntimeError, match="cublas_workspace_config"):
        verify_compute(contract)


def test_explicit_disable_does_not_require_workspace(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    torch.use_deterministic_algorithms(True, warn_only=True)
    contract = compute_contract(deterministic_algorithms=False)
    configure_compute(contract)
    assert verify_compute(contract)["passed"]
    assert not torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()


def test_bound_workspace_rejects_drift_between_valid_values(tmp_path, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    contract = compute_contract(deterministic_algorithms=True)
    preflight = prepare_compute_environment(contract)
    contract["cublas_workspace_config"] = preflight["CUBLAS_WORKSPACE_CONFIG"]
    configure_compute(contract)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    before = compute_state()
    for operation in (prepare_compute_environment, configure_compute):
        with pytest.raises(RuntimeError, match="differs from preflight"):
            operation(contract)
        assert compute_state() == before
    receipt = tmp_path / "workspace-drift.json"
    with pytest.raises(RuntimeError, match="cublas_workspace_config"):
        verify_compute(contract, path=receipt)
    assert json.loads(receipt.read_text())["mismatches"]["cublas_workspace_config"] == {
        "expected": ":4096:8",
        "actual": ":16:8",
    }


@pytest.mark.parametrize("binding", [None, True, ":4096:4"])
def test_workspace_binding_requires_an_explicit_supported_value(binding):
    contract = {**compute_contract(deterministic_algorithms=True), "cublas_workspace_config": binding}
    for operation in (prepare_compute_environment, configure_compute, verify_compute):
        with pytest.raises(ValueError, match="binding must"):
            operation(contract)


def test_workspace_binding_cannot_silently_enable_determinism():
    for enabled in (None, False):
        contract = {**compute_contract(deterministic_algorithms=enabled), "cublas_workspace_config": ":4096:8"}
        for operation in (prepare_compute_environment, configure_compute, verify_compute):
            with pytest.raises(ValueError, match="requires deterministic_algorithms=True"):
                operation(contract)


def test_worker_inherits_environment_without_parent_python_preflight_state(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    assert prepare_compute_environment(compute_contract(deterministic_algorithms=True))["passed"]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import torch",
                    "from tools.ci.pi05_matched_compute import compute_contract, configure_compute, verify_compute",
                    "torch.cuda.is_initialized = lambda: True",  # Actor can configure after model construction.
                    "contract = compute_contract(deterministic_algorithms=True)",
                    "configure_compute(contract)",
                    "assert verify_compute(contract)['passed']",
                ]
            ),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("initial", [True, False])
def test_omitted_mha_contract_preserves_existing_runtime(initial):
    torch.backends.mha.set_fastpath_enabled(initial)
    contract = compute_contract()
    assert "mha_fastpath_enabled" not in contract
    configure_compute(contract)
    assert compute_state()["mha_fastpath_enabled"] is initial


@pytest.mark.parametrize("policy, expected", [("enabled", True), ("disabled", False)])
def test_explicit_mha_contract_rejects_later_drift_before_forward(tmp_path, policy, expected):
    contract = compute_contract(mha_fastpath=policy)
    configure_compute(contract)
    assert compute_state()["mha_fastpath_enabled"] is expected
    model = torch.nn.Linear(2, 1)
    calls = []
    model.register_forward_hook(lambda *_: calls.append(True))
    path = tmp_path / "forward.json"
    observe_first_forward(model, contract, path=path)
    torch.backends.mha.set_fastpath_enabled(not expected)
    with pytest.raises(RuntimeError, match="mha_fastpath_enabled"):
        model(torch.ones(1, 2))
    assert not calls
    assert json.loads(path.read_text())["mismatches"]["mha_fastpath_enabled"] == {
        "expected": expected,
        "actual": not expected,
    }


@pytest.mark.parametrize("precision", ["high", "highest"])
def test_first_forward_preserves_mixed_storage_values_rng_and_gradients(tmp_path, precision):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2).bfloat16())
    # This is the model-construction side effect in original Pi0.
    torch.set_float32_matmul_precision("high")
    inventory = {name: (parameter.dtype, parameter.detach().clone()) for name, parameter in model.named_parameters()}
    contract = compute_contract(precision)
    report = configure_compute(contract)
    assert report["before_configuration"]["float32_matmul_precision"] == "high"
    assert report["actual"]["float32_matmul_precision"] == precision
    path = tmp_path / "first-forward.json"
    observe_first_forward(model[0], contract, path=path)
    rng = torch.get_rng_state().clone()
    output = model[0](torch.ones(1, 2))
    output.sum().backward()
    assert path.is_file() and json.loads(path.read_text())["passed"]
    assert model[0].weight.grad is not None
    assert torch.equal(rng, torch.get_rng_state())
    for name, parameter in model.named_parameters():
        dtype, value = inventory[name]
        assert parameter.dtype == dtype and torch.equal(parameter, value)
    first_receipt = path.read_bytes()
    model[0](torch.ones(1, 2))
    assert path.read_bytes() == first_receipt


@pytest.mark.parametrize("drift", ["matmul", "cudnn"])
def test_changed_runtime_fails_before_model_execution_and_records_failure(tmp_path, drift):
    contract = compute_contract("highest")
    configure_compute(contract)
    model = torch.nn.Linear(2, 1)
    path = tmp_path / "first-forward.json"
    observe_first_forward(model, contract, path=path)
    calls = []
    model.register_forward_hook(lambda *_: calls.append(True))
    if drift == "matmul":
        torch.set_float32_matmul_precision("high")
    else:
        torch.backends.cudnn.allow_tf32 = False
    with pytest.raises(RuntimeError, match="changed before execution"):
        model(torch.ones(1, 2))
    receipt = json.loads(path.read_text())
    assert receipt["passed"] is False and receipt["mismatches"] and not calls
    assert compute_state() == receipt["actual"]  # Observing must not repair drift.


def test_compute_contract_rejects_unmatched_modes():
    with pytest.raises(ValueError, match="high or highest"):
        compute_contract("medium")
    with pytest.raises(ValueError, match="disabled autocast"):
        configure_compute({**compute_contract(), "autocast": True})
    with pytest.raises(ValueError, match="mha_fastpath"):
        compute_contract(mha_fastpath="false")
    with pytest.raises(ValueError, match="boolean"):
        configure_compute({**compute_contract(), "mha_fastpath_enabled": "false"})


def test_shared_compute_and_original_eval_do_not_import_enactive():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import sys, torch",
                    "from tools.ci.pi05_maniskill_eval import guard_original_imports, COMPUTE",
                    "guard_original_imports('original')",
                    "from tools.ci.pi05_matched_compute import configure_compute, verify_compute",
                    "configure_compute(COMPUTE)",
                    "assert verify_compute(COMPUTE)['passed']",
                    "assert not any(n == 'enactive' or n.startswith('enactive.') for n in sys.modules)",
                    "assert not torch.cuda.is_initialized()",
                ]
            ),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_stage1_worker_sets_control_after_parent_initialization(tmp_path, monkeypatch):
    pytest.importorskip("rlinf")
    pytest.importorskip("ray")
    pytest.importorskip("torchdata")
    from tools.ci import pi05_maniskill_stage1 as stage1
    from omegaconf import OmegaConf

    class TinyWorker(stage1.EnactiveVlaSftWorker):
        def __init__(self):
            self.cfg = OmegaConf.create(
                {"enactive_sft": {"output": str(tmp_path), "compute": compute_contract("highest")}}
            )
            self._rank = 3

        def _fsdp_wrap_contract(self):
            # This test isolates post-parent compute configuration, not FSDP construction.
            return {"fixture": "CPU linear, no FSDP wrapper"}

    def native_init(worker):
        torch.set_float32_matmul_precision("high")
        worker.model = torch.nn.Linear(2, 1)

    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "init_worker", native_init)
    worker = TinyWorker()
    worker.init_worker()
    assert torch.get_float32_matmul_precision() == "highest"
    runtime = json.loads((tmp_path / "runtime-rank-3.json").read_text())
    assert runtime["before_configuration"]["float32_matmul_precision"] == "high"
    assert not (tmp_path / "first-forward-rank-3.json").exists()
    worker.model(torch.ones(1, 2))
    assert json.loads((tmp_path / "first-forward-rank-3.json").read_text())["passed"]


def test_eval_receipt_and_stage1_share_default_arithmetic():
    from tools.ci.pi05_maniskill_eval import COMPUTE

    assert {key: COMPUTE[key] for key in compute_contract()} == compute_contract()
    configure_compute(COMPUTE)
    assert verify_compute(COMPUTE)["passed"]
