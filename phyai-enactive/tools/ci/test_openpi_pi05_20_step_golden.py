from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from tools.openpi import pi05_ci_golden as golden
from tools.openpi.lockstep_io import FIXTURE_FIELDS, atomic_json, compact_array_sample, compact_fixture_samples, publish_fixture
from tools.openpi.run_openpi_pi05_lockstep import _prepare_replay


REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = REPO_ROOT / golden.GOLDEN_DIR


def test_checked_in_openpi_pi05_golden_covers_twenty_real_updates() -> None:
    manifest = golden.validate_golden(repo=REPO_ROOT, golden_dir=GOLDEN_DIR)

    assert manifest["profile"] == "sdpa"
    if "operator_value_naming_migration" in manifest:
        previous_model_path = "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_pi05.yaml"
        assert manifest["model_config_path_migration"] == {previous_model_path: golden.MODEL_CONFIG_PATH}
        migration = manifest["configuration_ownership_migration"]
        assert migration["previous_configs"][golden.MODEL_CONFIG_PATH] == (
            "6b88f189563200cab3b525075333aa4f063f3156604f75670cb4ef7aaab5f8bc"
        )
        assert manifest["configs"] != migration["current_configs"]
        assert manifest["tensor_archive"]["sha256"] == "743fc1301067f491d2bcb88c95aa25ee203646b64afc72331753bba36932c2f6"
        assert manifest["official_fixture_contracts"]["archive"]["sha256"] == (
            "77818c3db71079de7c0ce77bea54ca584be480eb351cb4c4c711840eb199cdbb"
        )
    assert manifest["num_steps"] == 20
    assert manifest["milestones"] == [1, 10, 20]
    assert manifest["global_batch_size"] == 256
    assert manifest["comparison"]["cross_framework_passed"] is True
    assert len(manifest["official_metrics"]) == manifest["num_steps"]
    assert len(manifest["enactive_metrics"]) == manifest["num_steps"]


def test_compact_tensor_sampling_is_deterministic_and_preserves_dtype() -> None:
    array = np.arange(150, dtype=np.float32).reshape(5, 10, 3)
    first_indices, first_values = compact_array_sample(array, sample_size=17)
    second_indices, second_values = compact_array_sample(array, sample_size=17)

    np.testing.assert_array_equal(first_indices, second_indices)
    np.testing.assert_array_equal(first_values, second_values)
    assert first_values.dtype == np.float32
    assert first_indices[0] == 0
    assert first_indices[-1] == array.size - 1


@pytest.mark.parametrize("command", ["export", "check", "verify-gpu"])
def test_cli_selects_only_sdpa(command: str, monkeypatch: pytest.MonkeyPatch) -> None:
    argv = ["golden", command]
    if command != "check":
        argv.extend(["--workspace", "workspace"])
    monkeypatch.setattr(sys, "argv", argv)
    args = golden.parse_args()
    assert args.profile == "sdpa"
    if command == "check":
        assert REPO_ROOT / args.golden_dir == GOLDEN_DIR
    if command == "export":
        assert REPO_ROOT / args.output_dir == GOLDEN_DIR
    monkeypatch.setattr(sys, "argv", [*argv, "--profile", "sdpa"])
    assert golden.parse_args().profile == "sdpa"
    for retired in ("grouped_fp32", "qk_softmax_fp32_torch_eager", "flash_attention_2", "all"):
        monkeypatch.setattr(sys, "argv", [*argv, "--profile", retired])
        with pytest.raises(SystemExit) as error:
            golden.parse_args()
        assert error.value.code == 2


@pytest.mark.parametrize(("field", "value", "error"), [
    ("profile", None, "profile"),
    ("profile", "grouped_fp32", "profile"),
    ("mot_attention_implementation", None, "explicit SDPA"),
    ("mot_attention_implementation", "grouped_fp32", "legacy MoT"),
    ("operator_value_naming_migration", {"original_identity": {}}, "original identity"),
    ("operators", {"mot_attention": {"numerics": "qk_softmax_fp32", "backend": "torch_eager"}}, "operators"),
])
def test_validator_rejects_missing_or_conflicting_identity(tmp_path: Path, field, value, error: str) -> None:
    manifest = json.loads((GOLDEN_DIR / "manifest.json").read_text())
    if value is None:
        del manifest[field]
    else:
        manifest[field] = value
    atomic_json(tmp_path / "manifest.json", manifest)
    with pytest.raises(ValueError, match=error):
        golden.validate_golden(repo=REPO_ROOT, golden_dir=tmp_path)


@pytest.mark.parametrize(("evidence", "error"), [
    ({}, "operators"),
    ({"mot_attention_implementation": "grouped_fp32"}, "conflicts with SDPA"),
    ({"operators": {"mot_attention": {"numerics": "qk_softmax_fp32", "backend": "torch_eager"}}}, "operators"),
])
def test_export_requires_recorded_sdpa_operators(tmp_path: Path, evidence: dict, error: str) -> None:
    atomic_json(tmp_path / "comparison.json", {
        "contract": "enactive.openpi.pi05.fsdp-lockstep-parity.v2", "passed": True, "cross_framework_passed": True,
        "num_steps": 20, "milestones": [1, 10, 20], "global_batch_size": 256, "official_global_batch_contract": True,
    })
    atomic_json(tmp_path / "enactive/complete.json", evidence)
    output = tmp_path / "golden"
    with pytest.raises(ValueError, match=error):
        golden.export_golden(repo=REPO_ROOT, workspace=tmp_path, output_dir=output)
    assert not output.exists()


def test_export_refuses_to_overwrite_unlabelled_evidence(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    atomic_json(manifest, {"contract": golden.GOLDEN_CONTRACT})
    original = manifest.read_bytes()
    with pytest.raises(ValueError, match="without the SDPA profile"):
        golden.export_golden(repo=REPO_ROOT, workspace=tmp_path / "run", output_dir=tmp_path, replace=True)
    assert manifest.read_bytes() == original


def test_compact_fixture_sampling_rejects_incomplete_official_batch() -> None:
    with pytest.raises(ValueError, match="missing"):
        compact_fixture_samples({"state": np.zeros((1, 32), dtype=np.float32)}, update_step=1)


def test_golden_validator_rejects_truncated_step_evidence(tmp_path: Path) -> None:
    copied = tmp_path / "golden"
    shutil.copytree(GOLDEN_DIR, copied)
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["num_steps"] = golden.MINIMUM_STEPS - 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="at least"):
        golden.validate_golden(repo=REPO_ROOT, golden_dir=copied)


def test_golden_validator_recomputes_the_scalar_trajectory(tmp_path: Path) -> None:
    copied = tmp_path / "golden"
    shutil.copytree(GOLDEN_DIR, copied)
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["enactive_metrics"][7]["loss"] *= 2.0
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="scalar trajectory"):
        golden.validate_golden(repo=REPO_ROOT, golden_dir=copied)


@pytest.mark.parametrize("relative", golden.CONFIG_PATHS)
def test_historical_golden_rejects_drift_in_each_current_recipe_file(tmp_path: Path, relative: str) -> None:
    for config_path in golden.CONFIG_PATHS:
        destination = tmp_path / config_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / config_path, destination)
    with (tmp_path / relative).open("a", encoding="utf-8") as config:
        config.write("\n")

    with pytest.raises(ValueError, match=f"config changed.*{relative}"):
        golden.validate_golden(repo=tmp_path, golden_dir=GOLDEN_DIR)


@pytest.mark.parametrize("relabel_as_current", [False, True])
def test_historical_golden_rejects_rewriting_the_recorded_recipe(
    tmp_path: Path, relabel_as_current: bool,
) -> None:
    manifest = json.loads((GOLDEN_DIR / "manifest.json").read_text(encoding="utf-8"))
    migration = manifest["configuration_ownership_migration"]
    manifest["configs"] = migration["current_configs"]
    if relabel_as_current:
        del manifest["configuration_ownership_migration"]
    atomic_json(tmp_path / "manifest.json", manifest)

    with pytest.raises(ValueError, match="historical recipe"):
        golden.validate_golden(repo=REPO_ROOT, golden_dir=tmp_path)


def test_historical_golden_validates_learning_rate_against_the_recorded_schedule(tmp_path: Path) -> None:
    copied = tmp_path / "golden"
    shutil.copytree(GOLDEN_DIR, copied)
    manifest = json.loads((copied / "manifest.json").read_text(encoding="utf-8"))
    manifest["enactive_metrics"][7]["learning_rate"] *= 2.0
    atomic_json(copied / "manifest.json", manifest)

    with pytest.raises(ValueError, match="learning rate diverges from the recipe scheduler at step 8"):
        golden.validate_golden(repo=REPO_ROOT, golden_dir=copied)


def test_prepared_checkpoint_reloads_sdpa_settings_and_keeps_base_intact(tmp_path: Path) -> None:
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from tools.openpi.convert_openpi_pi05_to_policy import build_policy_pi05_config

    base_dir = tmp_path / "base"
    config = build_policy_pi05_config(action_horizon=10, discrete_state_input=False).to_dict()
    config["training_attention_execution"] = "joint"
    config["dit_config"]["generator_cfg"]["training_attention_execution"] = "joint"
    atomic_json(base_dir / "config.json", config)
    original = (base_dir / "config.json").read_bytes()
    (base_dir / "model.safetensors").write_bytes(b"stub")

    settings = golden.sdpa_model_settings(REPO_ROOT)
    out = golden._prepare_profile_checkpoint(
        base_checkpoint=base_dir,
        profile_checkpoint=tmp_path / "profile_ckpt",
        settings=settings,
    )
    assert (out / "model.safetensors").read_bytes() == b"stub"
    assert not (out / "model.safetensors").is_symlink()
    loaded = ActionFlowConfig.from_pretrained(out)
    assert loaded.training_attention_execution == "split"
    assert loaded.operators == settings.operators
    assert loaded.operators["mot_attention"] == {"numerics": "scaled_dot_product", "backend": "torch_sdpa"}
    assert loaded.operators["vision_attention"] == config["operators"]["vision_attention"]
    assert (base_dir / "config.json").read_bytes() == original


@pytest.mark.parametrize(("mode", "matching_worker"), [
    ("sequential", True), ("concurrent", True), ("replay", True), ("replay", False),
])
def test_verify_gpu_dispatches_once_and_checks_worker_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, matching_worker: bool,
) -> None:
    baseline = tmp_path / "baseline"
    init = baseline / "init_checkpoint"
    atomic_json(init / "config.json", {})
    atomic_json(baseline / "lockstep/official/complete.json", {"train_py_sha256": golden.OFFICIAL_TRAIN_PY_SHA256})
    work = tmp_path / "work"
    lockstep = work / "sdpa/lockstep"
    calls = []

    def run_worker(command, **kwargs):
        calls.append(command)
        assert Path(command[command.index("--workspace") + 1]) == lockstep
        checkpoint = Path(command[command.index("--enactive-checkpoint") + 1])
        config = json.loads((checkpoint / "config.json").read_text())
        operators = json.loads(command[command.index("--expected-operators") + 1])
        assert operators == config["operators"]
        assert operators["mot_attention"] == {"numerics": "scaled_dot_product", "backend": "torch_sdpa"}
        if mode == "replay":
            assert command[command.index("--replay-reference") + 1] == str(baseline / "lockstep")
            assert "--openpi-python" not in command
        else:
            assert command[command.index("--execution-mode") + 1] == mode
            assert "--openpi-python" in command and "--replay-reference" not in command
            assert ("--keep-fixtures" in command) == (mode == "sequential")
        if not matching_worker:
            operators["mot_attention"] = {"numerics": "qk_softmax_fp32", "backend": "torch_eager"}
        atomic_json(lockstep / "enactive/complete.json", {
            "operators": operators, "training_attention_execution": config["training_attention_execution"],
        })
        atomic_json(lockstep / "comparison.json", {"cross_framework_passed": True})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(golden.subprocess, "run", run_worker)
    summary = golden.verify_gpu(
        repo=REPO_ROOT, workspace=work, openpi_root=tmp_path, openpi_python=Path(sys.executable),
        enactive_python=Path(sys.executable), jax_checkpoint=tmp_path,
        enactive_checkpoint=None if mode == "replay" else init,
        replay_baseline=baseline if mode == "replay" else None,
        execution_mode="sequential" if mode == "replay" else mode, keep_fixtures=mode == "sequential",
    )
    assert len(calls) == 1
    assert set(summary["profiles"]) == {"sdpa"}
    assert summary["execution_mode"] == mode
    assert summary["passed"] is matching_worker
    assert json.loads((init / "config.json").read_text()) == {}


def test_openpi_lockstep_gpu_workflow_invokes_verify_gpu() -> None:
    workflow_path = REPO_ROOT / ".github/workflows/openpi-pi05-lockstep.yml"
    workflow = yaml.load(workflow_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert "profile" not in workflow["on"]["workflow_dispatch"]["inputs"]
    job = workflow["jobs"]["lockstep-parity"]
    assert job["runs-on"] == ["self-hosted", "linux", "x64", "gpu"]
    steps_text = "\n".join(str(step.get("run", "")) for step in job["steps"])
    assert "tools.openpi.pi05_ci_golden verify-gpu" in steps_text
    upload = next(step["with"] for step in job["steps"] if step.get("uses", "").startswith("actions/upload-artifact@"))
    assert "sdpa/lockstep/comparison.json" in upload["path"]
    assert "*/lockstep/" not in upload["path"]


def test_replay_rejects_full_inputs_from_a_different_official_trajectory(tmp_path: Path) -> None:
    official = tmp_path / "official"
    atomic_json(official / "complete.json", {
        "contract": "enactive.openpi.pi05.official-lockstep.v1",
        "num_steps": 1,
        "batch_size": 4,
        "milestones": [1],
    })
    np.savez(official / "step-000001.npz")
    arrays = {name: np.ones((4, 1), dtype=np.float32) for name in FIXTURE_FIELDS}
    fixture, manifest = publish_fixture(tmp_path / "exchange", update_step=1, arrays=arrays)
    record = {
        "update_step": 1,
        "fixture_sha256": {name: value["sha256"] for name, value in manifest["arrays"].items()},
    }
    metrics = official / "metrics.jsonl"
    metrics.write_text(json.dumps(record) + "\n", encoding="utf-8")
    args = SimpleNamespace(num_steps=1, global_batch_size=4, milestones=[1])
    assert _prepare_replay(tmp_path, args)[1] == [fixture]

    other = tmp_path / "other-exchange"
    arrays["noise"] = np.zeros((4, 1), dtype=np.float32)
    _, other_manifest = publish_fixture(other, update_step=1, arrays=arrays)
    record["fixture_sha256"]["noise"] = other_manifest["arrays"]["noise"]["sha256"]
    metrics.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match official input at step 1"):
        _prepare_replay(tmp_path, args)
