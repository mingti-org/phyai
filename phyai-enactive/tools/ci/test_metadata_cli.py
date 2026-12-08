"""Metadata rebuild resolves data and model through the public preset owners."""
from pathlib import Path

import pytest

from cli import app
from cli.commands import metadata


def test_metadata_rebuild_resolves_data_preset_and_forwards_current_arguments(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(metadata, "run_process", lambda args, cmd, **kwargs: calls.append(cmd) or 0)
    assert app.run([
        "metadata", "rebuild", "--config", "gr00t__seg_ce_r2r_rxr__h16",
        "--model", "default", "--output-dir", str(tmp_path),
    ]) == 0
    command = calls[0]
    assert command[2] == "--config"
    assert Path(command[3]).name == "gr00t__seg_ce_r2r_rxr__h16.yaml"
    assert command[4] == "--model-config"
    assert Path(command[5]).name == "enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml"
    assert command[6:] == ["--output-dir", str(tmp_path)]


def test_metadata_rebuild_requires_explicit_model():
    with pytest.raises(SystemExit) as exc:
        app.run(["metadata", "rebuild", "--config", "default", "--output-dir", "output"])
    assert exc.value.code == 2


@pytest.mark.parametrize("retired", ["--dataset-path", "--data-config-name", "--relpose-max-samples"])
def test_metadata_rebuild_rejects_retired_partial_config_inputs(retired):
    with pytest.raises(SystemExit) as exc:
        app.run(["metadata", "rebuild", "--config", "default", "--model", "default",
                 "--output-dir", "output", retired, "1"])
    assert exc.value.code == 2
