from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from cli.app import run
from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    CHECKPOINT_MANIFEST_SCHEMA,
    CHECKPOINT_MANIFEST_VERSION,
    NORMALIZATION_FILENAME,
    VLA_METADATA_FILENAME,
)
from enactive.core.checkpoint.sidecars import save_vla_checkpoint_metadata
from enactive.core.checkpoint.training_lifecycle import (
    TRAINING_COMPLETE_FILENAME,
    finalize_training_output,
)
from enactive.modeling.models.layerwise.components import generator_core_spec


def _save_training_sidecars(directory: Path, *, contract: str | None, normalization: dict | None) -> None:
    directory.mkdir()
    config = {
        "model_type": "layerwise",
        "generator_core": "action_flow",
        "operators": generator_core_spec("action_flow").operators.default_selections(),
    }
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "trainer_state.json").write_text('{"global_step": 12}', encoding="utf-8")
    save_file({"fixture.weight": np.zeros(1, dtype=np.float32)}, directory / "model.safetensors")
    runtime = {"artifact_stage": "training"}
    if contract is not None:
        runtime["online_policy_contract"] = contract
    if contract == "navigation":
        runtime["canonical_history_target_path_length_m"] = None
    save_vla_checkpoint_metadata(
        directory,
        metadata_payload={},
        normalization_payload=normalization,
        manifest_payload={
            "schema": CHECKPOINT_MANIFEST_SCHEMA,
            "version": CHECKPOINT_MANIFEST_VERSION,
            "model_family": "layerwise",
            "metadata_file": VLA_METADATA_FILENAME,
            "global_step": 12,
            "runtime": runtime,
        },
    )


def _range_stats() -> dict:
    return {
        "state": {"q01": [-1.0] * 8, "q99": [1.0] * 8},
        "action": {"q01": [-1.0] * 7, "q99": [1.0] * 7},
    }


def test_malformed_manipulation_sidecar_blocks_manifest_publication(tmp_path: Path) -> None:
    checkpoint = tmp_path / "final-policy"
    normalization = _range_stats()
    del normalization["action"]["q99"]

    with pytest.raises(ValueError, match=r"Policy normalization sidecar is missing action\.q01/q99"):
        _save_training_sidecars(checkpoint, contract="manipulation", normalization=normalization)

    assert not (checkpoint / CHECKPOINT_MANIFEST_FILENAME).exists()
    assert not (checkpoint / TRAINING_COMPLETE_FILENAME).exists()


@pytest.mark.parametrize(
    ("remove_file", "diagnostic"),
    [
        (False, "Policy normalization sidecar is missing action.q01/q99"),
        (True, "Checkpoint manifest declares missing normalization_file"),
    ],
    ids=["missing-key", "missing-file"],
)
def test_copied_final_manipulation_policy_is_checked_on_read(
    tmp_path: Path, capsys, remove_file: bool, diagnostic: str
) -> None:
    healthy = tmp_path / "complete"
    _save_training_sidecars(healthy, contract="manipulation", normalization=_range_stats())
    finalize_training_output(healthy, global_step=12)

    assert run(["ckpt", "validate", str(healthy), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    checkpoint = tmp_path / "copied-policy"
    shutil.copytree(healthy, checkpoint)
    normalization_path = checkpoint / NORMALIZATION_FILENAME
    if remove_file:
        normalization_path.unlink()
    else:
        normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
        del normalization["action"]["q99"]
        normalization_path.write_text(json.dumps(normalization), encoding="utf-8")

    assert run(["ckpt", "validate", str(checkpoint), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert any(diagnostic in check["detail"] for check in payload["checks"] if not check["ok"])

    with pytest.raises(ValueError) as error:
        finalize_training_output(checkpoint, global_step=12)
    assert diagnostic in str(error.value)
    assert not (checkpoint / TRAINING_COMPLETE_FILENAME).exists()


@pytest.mark.parametrize(
    ("contract", "normalization"),
    [
        pytest.param(None, {}, id="legacy-implicit-contract"),
        pytest.param(
            "navigation",
            {
                "state": {"min": [-1.0] * 4, "max": [1.0] * 4},
                "action": {"q01": [[-1.0] * 4], "q99": [[1.0] * 4]},
            },
            id="navigation",
        ),
        pytest.param("manipulation", None, id="normalized-only"),
    ],
)
def test_other_sidecar_contracts_remain_publishable(
    tmp_path: Path, contract: str | None, normalization: dict | None
) -> None:
    checkpoint = tmp_path / "final-policy"
    _save_training_sidecars(checkpoint, contract=contract, normalization=normalization)

    assert finalize_training_output(checkpoint, global_step=12)["global_step"] == 12
