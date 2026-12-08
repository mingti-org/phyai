from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from cli.app import run
from cli.core.validation import checkpoint_checks, checks_payload
from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_SCHEMA,
    CHECKPOINT_MANIFEST_VERSION,
    VLA_METADATA_FILENAME,
)
from enactive.modeling.components.vlm.attention_config import VISION_ATTENTION_CONTRACT_VERSION
from enactive.modeling.models.layerwise.components import generator_core_spec


def _write_safetensors_header(path: Path, *, tensor_name: str = "weight") -> None:
    header = json.dumps(
        {
            "__metadata__": {"format": "pt"},
            tensor_name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 4)


def _write_checkpoint_contract(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "layerwise",
                "generator_core": "action_flow",
                "operators": generator_core_spec("action_flow").operators.default_selections(),
            }
        ),
        encoding="utf-8",
    )
    (path / VLA_METADATA_FILENAME).write_text("{}", encoding="utf-8")
    (path / "checkpoint_manifest.json").write_text(
        json.dumps(
            {
                "schema": CHECKPOINT_MANIFEST_SCHEMA,
                "version": CHECKPOINT_MANIFEST_VERSION,
                "model_family": "layerwise",
                "metadata_file": VLA_METADATA_FILENAME,
                "runtime": {"artifact_stage": "converted_policy"},
            }
        ),
        encoding="utf-8",
    )


def _by_name(checks):
    return {check.name: check for check in checks}


@pytest.mark.parametrize(
    ("action_fields", "expected_dim", "inspect_file"),
    [
        ({"dit_config": {"generator_cfg": {"action_dim": 32}}}, 32, False),
        ({"dit_config": {"action_dim": 16, "generator_cfg": {"action_dim": 32}}}, 16, True),
        ({"action_dim": 8, "dit_config": {"action_dim": 16, "generator_cfg": {"action_dim": 32}}}, 8, False),
        ({}, None, False),
    ],
)
def test_checkpoint_inspect_reports_saved_action_dim(tmp_path, capsys, action_fields, expected_dim, inspect_file):
    config_path = tmp_path / "config.json"
    operators = generator_core_spec("action_flow").operators.default_selections()
    config_path.write_text(
        json.dumps(
            {
                "model_type": "layerwise",
                "generator_core": "action_flow",
                "understander_backend": "paligemma",
                "vlm_config": {"vision_attention_contract_version": VISION_ATTENTION_CONTRACT_VERSION},
                "state_input_mode": "und",
                "operators": operators,
                **action_fields,
            }
        ),
        encoding="utf-8",
    )
    target = config_path if inspect_file else tmp_path

    assert run(["ckpt", "inspect", str(target), "--json"]) == 0
    captured = capsys.readouterr()
    assert not captured.err
    payload = json.loads(captured.out)
    assert payload["path"] == str(target)
    assert payload["model_type"] == "layerwise"
    assert payload["understander_backend"] == "paligemma"
    assert payload["state_input_mode"] == "und"
    assert payload["action_dim"] == expected_dim
    assert payload["operators"] == operators
    assert payload["files"] == {
        "config": True,
        "metadata": False,
        "manifest": False,
        "normalization": False,
        "action_tokenizer": False,
        "policy_tokenizer": False,
    }


@pytest.mark.parametrize(
    ("config_text", "detail"),
    [
        (None, "config.json"),
        ("{", "JSON"),
        ("[]", "object"),
        ('{"dit_config": {"generator_cfg": []}}', "dit_config.generator_cfg"),
        ('{"model_type": "layerwise", "generator_core": "action_flow"}', "migrate_artifact_schema.py"),
        ('{"dit_config": {"generator_cfg": {"rtc_training_delay_sampling": "uniform"}}}', "retired training RTC"),
    ],
)
def test_checkpoint_inspect_reports_invalid_config_as_json(tmp_path, capsys, config_text, detail):
    config_path = tmp_path / "config.json"
    if config_text is not None:
        config_path.write_text(config_text, encoding="utf-8")

    status = run(["ckpt", "inspect", str(tmp_path), "--json"])

    captured = capsys.readouterr()
    assert not captured.err
    payload = json.loads(captured.out)
    assert status == payload["code"] == 2
    assert payload["ok"] is False
    assert str(tmp_path) in payload["error"]
    assert detail in payload["error"]


@pytest.mark.parametrize("as_json", [False, True])
def test_checkpoint_inspect_rejects_missing_path_even_with_sibling_config(tmp_path, capsys, as_json):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    target = tmp_path / "missing"

    status = run(["ckpt", "inspect", str(target), *(["--json"] if as_json else [])])

    captured = capsys.readouterr()
    assert status == 2
    if as_json:
        assert not captured.err
        payload = json.loads(captured.out)
        assert payload["ok"] is False
        assert payload["code"] == status
        assert str(target) in payload["error"]
    else:
        assert not captured.out
        assert str(target) in captured.err


def test_checkpoint_checks_validate_schema_and_local_artifacts(tmp_path) -> None:
    checkpoint = tmp_path / "policy-step-1"
    _write_checkpoint_contract(checkpoint)
    _write_safetensors_header(checkpoint / "model.safetensors")

    checks = checkpoint_checks(checkpoint)
    by_name = _by_name(checks)

    assert checks_payload(checks)["ok"] is True
    assert by_name["config.json"].ok is True
    assert by_name["checkpoint manifest"].ok is True
    assert by_name["checkpoint artifact contract"].ok is True


def test_checkpoint_checks_reject_retired_rtc_fields(tmp_path) -> None:
    checkpoint = tmp_path / "policy-step-1"
    _write_checkpoint_contract(checkpoint)
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["dit_config"] = {
        "generator_cfg": {"rtc_training_delay_sampling": "uniform"}
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    _write_safetensors_header(checkpoint / "model.safetensors")

    checks = checkpoint_checks(checkpoint)
    artifact = _by_name(checks)["checkpoint artifact contract"]

    assert checks_payload(checks)["ok"] is False
    assert artifact.ok is False
    assert "migrate_artifact_schema.py" in artifact.detail


def test_checkpoint_checks_do_not_borrow_parent_sidecars(tmp_path) -> None:
    _write_checkpoint_contract(tmp_path)
    checkpoint = tmp_path / "policy-step-2"
    checkpoint.mkdir()
    (tmp_path / "action_tokenizer_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "config.json").replace(checkpoint / "config.json")
    _write_safetensors_header(checkpoint / "model.safetensors")

    by_name = _by_name(checkpoint_checks(checkpoint))

    assert by_name["vla metadata"].ok is False
    assert by_name["checkpoint manifest"].ok is False
    assert by_name["action tokenizer config"].ok is False
    assert by_name["tokenizer sidecar"].ok is False


def test_checkpoint_checks_verify_every_indexed_shard_exists(tmp_path) -> None:
    checkpoint = tmp_path / "policy-step-3"
    _write_checkpoint_contract(checkpoint)
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "generator.first": "model-00001-of-00002.safetensors",
                    "generator.second": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors_header(checkpoint / "model-00001-of-00002.safetensors")

    model_weights = _by_name(checkpoint_checks(checkpoint))["model weights"]

    assert model_weights.ok is False
    assert "model-00002-of-00002.safetensors" in model_weights.detail


def test_checkpoint_checks_accept_complete_local_weight_index(tmp_path) -> None:
    checkpoint = tmp_path / "policy-step-4"
    _write_checkpoint_contract(checkpoint)
    shards = {
        "generator.first": "model-00001-of-00002.safetensors",
        "generator.second": "model-00002-of-00002.safetensors",
    }
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": shards}),
        encoding="utf-8",
    )
    for tensor_name, shard in shards.items():
        _write_safetensors_header(checkpoint / shard, tensor_name=tensor_name)

    model_weights = _by_name(checkpoint_checks(checkpoint))["model weights"]

    assert model_weights.ok is True
    assert _by_name(checkpoint_checks(checkpoint))["checkpoint artifact contract"].ok is True


def test_checkpoint_checks_reject_index_paths_outside_checkpoint(tmp_path) -> None:
    checkpoint = tmp_path / "policy-step-5"
    _write_checkpoint_contract(checkpoint)
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"generator.weight": "../model.safetensors"}}),
        encoding="utf-8",
    )

    model_weights = _by_name(checkpoint_checks(checkpoint))["model weights"]

    assert model_weights.ok is False
    assert "checkpoint-local" in model_weights.detail


def test_checkpoint_checks_reject_opaque_pytorch_pickle_weights(tmp_path) -> None:
    checkpoint = tmp_path / "policy-step-6"
    _write_checkpoint_contract(checkpoint)
    (checkpoint / "pytorch_model.bin").write_bytes(b"opaque-pickle")

    model_weights = _by_name(checkpoint_checks(checkpoint))["model weights"]

    assert model_weights.ok is False
    assert "requires verified safetensors" in model_weights.detail


def test_checkpoint_checks_reject_unindexed_stale_safetensors_shards(tmp_path) -> None:
    checkpoint = tmp_path / "policy-step-7"
    _write_checkpoint_contract(checkpoint)
    shard = "model-00001-of-00001.safetensors"
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"generator.weight": shard}}),
        encoding="utf-8",
    )
    _write_safetensors_header(checkpoint / shard, tensor_name="generator.weight")
    _write_safetensors_header(checkpoint / "model-stale.safetensors")

    model_weights = _by_name(checkpoint_checks(checkpoint))["model weights"]

    assert model_weights.ok is False
    assert "model-stale.safetensors" in model_weights.detail


def test_checkpoint_checks_reject_stale_shards_beside_single_weights(tmp_path) -> None:
    _write_checkpoint_contract(tmp_path)
    _write_safetensors_header(tmp_path / "model.safetensors")
    _write_safetensors_header(tmp_path / "model-00001-of-00001.safetensors")

    by_name = _by_name(checkpoint_checks(tmp_path))

    assert by_name["model weights"].ok is False
    assert by_name["checkpoint artifact contract"].ok is False


def test_checkpoint_checks_validate_tensor_file_contents(tmp_path) -> None:
    _write_checkpoint_contract(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"not a tensor header")

    by_name = _by_name(checkpoint_checks(tmp_path))

    assert by_name["model weights"].ok is False
    assert by_name["checkpoint artifact contract"].ok is False
