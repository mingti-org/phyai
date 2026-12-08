import json
from pathlib import Path

import pytest
import yaml

from cli.app import run
from enactive.training.rl import launcher
from enactive.training.rl.config import load_rl_config
from tools.ci.fixtures.rl_policy_checkpoint import write_rl_policy_checkpoint


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("entry", [
    ["train", "validate"], ["train", "plan"], ["train", "--dry-run", "--config"],
    ["train", "plan-evaluate", "--engine", "canary"],
])
def test_online_job_uses_selected_checkout(tmp_path, monkeypatch, capsys, entry):
    repo = tmp_path / "checkout"
    (repo / "enactive").mkdir(parents=True)
    (repo / "pyproject.toml").touch()
    rlinf = repo / "third_party/RLinf/rlinf/models/embodiment"
    rlinf.mkdir(parents=True)
    (rlinf / "base_policy.py").touch()
    monkeypatch.setattr(launcher, "_assert_rlinf_submodule_clean", lambda *args: None)
    monkeypatch.setenv("ENACTIVE_RL_MODEL_PATH", str(write_rl_policy_checkpoint(tmp_path / "policy", width=5)))
    monkeypatch.setenv("ENACTIVE_RL_EXCLUDE_EPISODE_IDS_PATH", "")
    monkeypatch.delenv("ENACTIVE_RAY_TMPDIR", raising=False)
    monkeypatch.chdir(tmp_path)
    recipe = ROOT / "scripts/configs/rl/habitat_validation_ppo_8habitat_1slot.yaml"
    job = yaml.safe_load(recipe.read_text())
    job["training"]["output_dir"] = "runs"
    job["training"].pop("learning_rate")
    job["runtime"] = "training.yaml"
    (repo / "jobs").mkdir()
    (repo / "jobs/training.yaml").write_text("training: {learning_rate: 0.0002}\n")
    (repo / "jobs/ppo.yaml").write_text(yaml.safe_dump(job))
    assert run(["--repo", str(repo), "--json", *entry, "jobs/ppo.yaml"]) == 0
    result = json.loads(capsys.readouterr().out)
    if "canary" in entry:
        assert result["engine"] == "canary" and Path(result["config"]) == repo / "jobs/ppo.yaml"
        return
    assert result["algorithm"] == "ppo"
    if "generated_config" in result:
        generated = Path(result["generated_config"])
        assert generated.is_relative_to(repo / "runs")
        assert yaml.safe_load(generated.read_text())["actor"]["optim"]["lr"] == 0.0002
        assert Path(result["ray_tmpdir"]).is_relative_to(repo / "runs")


def test_job_model_alias_reads_selected_repository(tmp_path):
    models = tmp_path / "cli/presets"
    models.mkdir(parents=True)
    (models / "models.yaml").write_text("entries: {full: model.yaml}\naliases: {local-alias: full}\n")
    (tmp_path / "job.yaml").write_text("model: {config: local-alias}\n")
    (tmp_path / "model.yaml").write_text("model: {model_type: layerwise}\n")
    assert load_rl_config(tmp_path / "job.yaml", repo=tmp_path)["model"]["config"] == {"model": {"model_type": "layerwise"}}


def test_replay_validation_uses_selected_repo_in_dry_run_and_seed_process(tmp_path, monkeypatch, capfd):
    from tools.ci.test_rlt_resume import _config

    repo = tmp_path / "checkout"
    (repo / "enactive").mkdir(parents=True)
    (repo / "pyproject.toml").touch()
    presets = repo / "cli/presets"
    presets.mkdir(parents=True)
    job = _config(tmp_path)
    (repo / "selected.yaml").write_text(yaml.safe_dump(job["model"]["config"]))
    (presets / "models.yaml").write_text("entries: {full: selected.yaml}\naliases: {checkout-only: full}\n")
    job["model"]["config"] = "checkout-only"
    job["training"].update(candidate_guard={"thresholds": {"max_gripper_mae_m": 0.01}},
                           replay_import={"snapshot": "snapshot", "episode_ids": ["episode"]})
    jobs = repo / "jobs"
    jobs.mkdir()
    (jobs / "guarded.yaml").write_text(yaml.safe_dump(job))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    output = tmp_path / "validation"
    command = ["--repo", str(repo), "--json", "train", "validate-updates", "jobs/guarded.yaml",
               "--output", str(output), "--seeds", "7", "--rounds", "2"]
    capfd.readouterr()
    assert run([*command, "--dry-run"]) == 0
    assert json.loads(capfd.readouterr().out)["seeds"] == [7]
    assert not output.exists()
    assert run(command) != 0
    result = capfd.readouterr()
    assert "Replay validation worker failed for seed 7" in json.loads(result.out)["error"]
    assert f"RLinf submodule is not initialized: {repo}/third_party/RLinf/" in result.err
