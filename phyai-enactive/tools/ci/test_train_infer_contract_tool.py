from __future__ import annotations

import json
import sys

import pytest
import torch
import yaml
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from safetensors.torch import save_file

from tools.training_eval_diagnostics import check_train_infer_contract as contract_check


@pytest.fixture(autouse=True)
def _clear_results():
    contract_check._RESULTS.clear()
    yield
    contract_check._RESULTS.clear()


@pytest.fixture
def manipulation_checkpoint(tmp_path):
    """A real loadable sidecar/weight layout, with no navigation metadata."""
    checkpoint = tmp_path / "converted"
    checkpoint.mkdir()
    config = {
        "model_type": "layerwise",
        "operators": ActionFlowConfig().operators,
        "generator_core": "action_flow",
        "action_horizon": 10,
        "prompt_path": "scripts/configs/prompts/openpi_pi05_instruction.py",
        "dit_config": {"generator_cfg": {"action_horizon": 10, "action_dim": 32, "state_input_mode": "und"}},
    }
    manifest = {
        "schema": "checkpoint_manifest",
        "version": 1,
        "model_family": "layerwise",
        "metadata_file": "vla_metadata.json",
        "normalization_file": "normalization.json",
        "runtime": {
            "artifact_stage": "converted_policy",
            "online_policy_contract": "manipulation",
            "action_horizon": 10,
        },
    }
    stats = {
        "state": {"q01": [-2.0] * 8, "q99": [2.0] * 8},
        "actions": {"q01": [-0.5] * 7, "q99": [0.5] * 7},
    }
    for name, payload in (
        ("config.json", config),
        ("checkpoint_manifest.json", manifest),
        ("vla_metadata.json", {}),
        ("normalization.json", stats),
    ):
        (checkpoint / name).write_text(json.dumps(payload), encoding="utf-8")
    save_file({"weight": torch.zeros(1)}, checkpoint / "model.safetensors")
    data_config = tmp_path / "data.yaml"
    data_config.write_text(yaml.safe_dump({
        "action_horizon": 10,
        "datasets": [{"adapter": "libero_joint_action", "path": "unused"}],
    }), encoding="utf-8")
    return checkpoint, data_config


def _run_main(monkeypatch, checkpoint, data_config):
    monkeypatch.setattr(sys, "argv", ["check_train_infer_contract.py", str(checkpoint), "--data-config", str(data_config)])
    return contract_check.main()


def _control_metadata(**fields) -> dict:
    action = {"action_contract": "control_command", "shape": [7], "control_mode": "test_controller", **fields}
    return {"control_action": {"control_mode": "test_controller", "modalities": {"action": {"actions": action}}}}


def test_converted_manipulation_uses_declared_contract_with_empty_metadata(
    manipulation_checkpoint, monkeypatch,
) -> None:
    checkpoint, data_config = manipulation_checkpoint
    from enactive.runtime.inference.navigation import checkpoint_runtime

    def navigation_resolver_must_not_run(*args, **kwargs):
        raise AssertionError("Manipulation must not consume navigation defaults")

    monkeypatch.setattr(checkpoint_runtime, "resolve_valid_action_dim", navigation_resolver_must_not_run)
    resolved = contract_check.check_runtime_resolution(checkpoint)
    assert resolved["online_policy_contract"] == "manipulation"
    assert resolved["action_space_kind"] == "manipulation"
    assert resolved["valid_action_dim"] == 7
    assert resolved["action_horizon"] == 10
    assert resolved["trajectory_representation"] == "step_delta"
    assert not {"hist_key_action_horizon", "hist_token_horizon", "understander_image_size", "embodiment_id"}.intersection(resolved)
    assert _run_main(monkeypatch, checkpoint, data_config) == 0
    statuses = {name: status for name, status, _ in contract_check._RESULTS}
    assert statuses["norm-stats-roundtrip"] == contract_check.PASS
    assert statuses["canonical-history-parity"] == contract_check.SKIP


@pytest.mark.parametrize("field,value,failed_check", [
    ("action_horizon", 12, "horizon-consistency"),
    ("valid_action_dim", 4, "action-contract-consistency"),
    ("trajectory_representation", "absolute_target", "action-contract-consistency"),
])
def test_manipulation_rejects_data_contract_drift(
    manipulation_checkpoint, monkeypatch, field, value, failed_check,
) -> None:
    checkpoint, data_config = manipulation_checkpoint
    data = yaml.safe_load(data_config.read_text())
    data[field] = value
    data_config.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert _run_main(monkeypatch, checkpoint, data_config) == 1
    assert any(name == failed_check and status == contract_check.FAIL for name, status, _ in contract_check._RESULTS)


@pytest.mark.parametrize("representation", ["chunk_anchor", "absolute_target"])
@pytest.mark.parametrize("declare_runtime", [False, True])
def test_manipulation_resolves_joint_metadata_without_requiring_runtime_duplicate(
    manipulation_checkpoint, representation, declare_runtime,
) -> None:
    checkpoint, _ = manipulation_checkpoint
    declaration = {
        "shape": [7],
        "absolute": representation == "absolute_target",
        "representation": representation,
    }
    if representation == "chunk_anchor":
        declaration["delta_mask"] = [True] * 6 + [False]
    (checkpoint / "vla_metadata.json").write_text(json.dumps({
        "joint_position": {"modalities": {"action": {"joint_position": declaration}}},
    }), encoding="utf-8")
    if declare_runtime:
        path = checkpoint / "checkpoint_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["runtime"]["trajectory_representation"] = representation
        path.write_text(json.dumps(manifest), encoding="utf-8")

    resolved = contract_check.check_runtime_resolution(checkpoint)

    assert resolved["action_space_kind"] == "joint_position"
    assert resolved["trajectory_representation"] == representation
    assert resolved["action_representation"] == representation
    assert resolved["valid_action_dim"] == 7


@pytest.mark.parametrize("representation,fields,declare_runtime", [
    ("absolute_target", {"absolute": True}, True),
    ("absolute_target", {"absolute": True}, False),
    ("step_delta", {}, True),
])
def test_manipulation_resolves_recorded_control_commands(
    manipulation_checkpoint, representation, fields, declare_runtime,
) -> None:
    checkpoint, _ = manipulation_checkpoint
    metadata = _control_metadata(representation=representation, **fields)
    (checkpoint / "vla_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    if declare_runtime:
        path = checkpoint / "checkpoint_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["runtime"]["trajectory_representation"] = representation
        path.write_text(json.dumps(manifest), encoding="utf-8")

    resolved = contract_check.check_runtime_resolution(checkpoint)

    assert resolved["action_space_kind"] == "manipulation"
    assert resolved["valid_action_dim"] == 7
    assert resolved["trajectory_representation"] == resolved["action_representation"] == representation


def test_absolute_control_metadata_rejects_step_delta_training_data(manipulation_checkpoint, monkeypatch) -> None:
    checkpoint, data_config = manipulation_checkpoint
    metadata = _control_metadata(representation="absolute_target", absolute=True)
    (checkpoint / "vla_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    assert _run_main(monkeypatch, checkpoint, data_config) == 1
    failures = [name for name, status, _ in contract_check._RESULTS if status == contract_check.FAIL]
    assert failures == ["action-contract-consistency"]


def test_control_metadata_rejects_conflicting_model_config_without_runtime_duplicate(manipulation_checkpoint) -> None:
    checkpoint, _ = manipulation_checkpoint
    metadata = _control_metadata(representation="absolute_target", absolute=True)
    (checkpoint / "vla_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    config["dit_config"]["generator_cfg"]["trajectory_representation"] = "step_delta"
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="trajectory_representation mismatch"):
        contract_check.check_runtime_resolution(checkpoint)


@pytest.mark.parametrize("metadata,error", [
    ({"control_action": {}}, "modalities.action.actions"),
    (_control_metadata(action_contract="joint_position"), "action_contract"),
    (_control_metadata(), "representation"),
    (_control_metadata(representation="absolute_target", absolute=False), "absolute flag"),
    (_control_metadata(representation="absolute_target", absolute=1), "absolute flag"),
    (_control_metadata(representation="absolute_target", shape=[8]), "normalization action_dim"),
    (_control_metadata(representation="step_delta", control_mode="different_controller"), "control_mode"),
    (_control_metadata(representation="chunk_anchor"), "Unsupported control_command representation"),
    ({**_control_metadata(representation="absolute_target"), "joint_position": {
        "modalities": {"action": {"joint_position": {"shape": [7], "absolute": True}}},
    }}, "both control_action and joint_position"),
])
def test_manipulation_rejects_invalid_control_metadata(manipulation_checkpoint, metadata, error) -> None:
    checkpoint, _ = manipulation_checkpoint
    (checkpoint / "vla_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        contract_check.check_runtime_resolution(checkpoint)


@pytest.mark.parametrize("metadata,declared_representation", [
    ({}, "chunk_anchor"),
    ({}, "absolute_target"),
    ({"joint_position": {"modalities": {"action": {"joint_position": {
        "shape": [7], "absolute": True, "representation": "absolute_target",
    }}}}}, "chunk_anchor"),
    (_control_metadata(representation="absolute_target", absolute=True), "step_delta"),
])
def test_manipulation_rejects_runtime_representation_that_disagrees_with_decoder(
    manipulation_checkpoint, metadata, declared_representation,
) -> None:
    checkpoint, _ = manipulation_checkpoint
    (checkpoint / "vla_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    path = checkpoint / "checkpoint_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["runtime"]["trajectory_representation"] = declared_representation
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="runtime.trajectory_representation disagrees"):
        contract_check.check_runtime_resolution(checkpoint)


@pytest.mark.parametrize("defect", ["weights", "normalization", "declared_dim", "declared_horizon", "joint_dim"])
def test_manipulation_does_not_bypass_checkpoint_validation(
    manipulation_checkpoint, monkeypatch, defect,
) -> None:
    checkpoint, data_config = manipulation_checkpoint
    if defect == "weights":
        (checkpoint / "model.safetensors").unlink()
    elif defect == "normalization":
        (checkpoint / "normalization.json").write_text("{}", encoding="utf-8")
    elif defect == "joint_dim":
        (checkpoint / "vla_metadata.json").write_text(json.dumps({
            "joint_position": {"modalities": {"action": {"joint_position": {"shape": [6], "absolute": True}}}},
        }), encoding="utf-8")
    else:
        path = checkpoint / "checkpoint_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["runtime"]["valid_action_dim" if defect == "declared_dim" else "action_horizon"] = 4
        path.write_text(json.dumps(manifest), encoding="utf-8")
    assert _run_main(monkeypatch, checkpoint, data_config) == 1
    assert contract_check._RESULTS[0][0:2] == ("runtime-resolution", contract_check.FAIL)


def test_empty_navigation_metadata_reports_failure_without_crashing(tmp_path) -> None:
    (tmp_path / "vla_metadata.json").write_text("{}", encoding="utf-8")
    data_config = tmp_path / "data.yaml"
    data_config.write_text("datasets: []", encoding="utf-8")
    contract_check.check_norm_stats_roundtrip(tmp_path, data_config, {"reduce_action_horizon_stats": False})
    assert contract_check._RESULTS[-1][0:2] == ("norm-stats-roundtrip", contract_check.FAIL)


@pytest.mark.parametrize(
    "representation",
    ("chunk_anchor", "absolute_target"),
)
def test_joint_position_action_contract_uses_data_representation(
    tmp_path,
    representation: str,
) -> None:
    data_config = tmp_path / "joint_position.yaml"
    data_config.write_text(
        yaml.safe_dump(
            {
                "action_horizon": 10,
                "trajectory_representation": representation,
                "datasets": [
                    {
                        "adapter": "joint_position",
                        "path": "datasets/example",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    resolved = {
        "action_space_kind": "joint_position",
        "trajectory_representation": representation,
        "valid_action_dim": 14,
        "action_representation": representation,
    }

    contract_check._RESULTS.clear()
    contract_check.check_action_contract_consistency(data_config, resolved)

    assert contract_check._RESULTS[-1][0:2] == (
        "action-contract-consistency",
        contract_check.PASS,
    )
