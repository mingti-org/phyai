"""Matched task routing, preserved recipes and honest workflow evidence."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

from tools.ci.rlt_upstream_control import PIN, parser as original_parser
from tools.ci.rlt_upstream_workflow import TASK, command, main, prepare_stage2


def assets():
    return {
        "original": {
            key: f"/assets/original/{key}"
            for key in (
                "upstream_root",
                "python",
                "norm_stats",
                "base_model",
                "feature_model",
                "dataset",
                "actor_checkpoint",
            )
        },
        "enactive": {
            **{
                key: f"/assets/enactive/{key}"
                for key in (
                    "python",
                    "checkpoint",
                    "stage1_config",
                    "reference_dir",
                    "pretrained_provenance",
                    "pretrained_provenance_sha256",
                    "stage2_control_receipt",
                    "feature_checkpoint",
                )
            },
            "compute_precision": "checkpoint",
            "parameter_precision": "auto",
        },
    }


@pytest.mark.parametrize(
    "stage,policy,model",
    [
        ("stage1", None, "base_model"),
        ("stage2", None, "feature_model"),
        ("evaluate", "P2", "feature_model"),
    ],
)
def test_original_routes_use_isolated_owner_parser(stage, policy, model):
    spec = assets()
    spec["original"]["policy"] = policy
    argv = command(spec, arm="original", stage=stage, output=Path("/new/run"), dry_run=True)
    assert argv[2] == "tools.ci.rlt_upstream_control"
    parsed = original_parser().parse_args(argv[3:])
    assert parsed.model == Path(spec["original"][model])
    assert parsed.python == Path(spec["original"]["python"])
    assert parsed.dry_run
    if policy:
        assert parsed.policy == policy
        assert bool(parsed.actor_checkpoint) == (policy == "P2")


@pytest.mark.parametrize("dry_run", [False, True])
def test_stage1_uses_matched_owner_and_explicit_admission(dry_run):
    spec = assets()
    argv = command(spec, arm="enactive", stage="stage1", output=Path("/new/run"), dry_run=dry_run)
    assert argv[:3] == [spec["enactive"]["python"], "-m", "tools.ci.pi05_maniskill_stage1"]
    assert argv[argv.index("--upstream-root") + 1] == spec["original"]["upstream_root"]
    for flag, name in (
        ("config", "stage1_config"),
        ("checkpoint", "checkpoint"),
        ("reference-dir", "reference_dir"),
        ("provenance", "pretrained_provenance"),
        ("provenance-sha256", "pretrained_provenance_sha256"),
    ):
        assert argv[argv.index("--" + flag) + 1] == spec["enactive"][name]
    assert ("--dry-run" in argv) == dry_run
    assert "--recipe" not in argv


@pytest.mark.parametrize("dry_run", [False, True])
def test_stage2_routes_through_public_rl_owner(dry_run):
    spec = assets()
    argv = command(spec, arm="enactive", stage="stage2", output=Path("/new/run"), dry_run=dry_run)
    assert argv[:5] == [spec["enactive"]["python"], "-m", "cli", "train", "plan" if dry_run else "--config"]
    assert argv[5] == "/new/run/stage2.yaml"
    assert argv[argv.index("--python") + 1] == spec["enactive"]["python"]


@pytest.mark.parametrize("stage", ["stage1", "stage2", "evaluate"])
def test_legacy_libero_specs_are_rejected(stage):
    spec = assets()
    spec["enactive"]["libero_root"] = "/libero"
    with pytest.raises(ValueError, match="Legacy LIBERO"):
        command(spec, arm="enactive", stage=stage, output=Path("/new/run"), dry_run=False)


def test_enactive_evaluation_does_not_route_into_training():
    spec = assets()
    spec["original"]["policy"] = "P2"
    with pytest.raises(ValueError, match="P2 evaluation"):
        command(spec, arm="enactive", stage="evaluate", output=Path("/new/run"), dry_run=False)


def control(tmp_path):
    spec = assets()
    root = tmp_path / "native"
    root.mkdir()
    env = {
        "init_params": {"id": TASK.split("/")[1]},
        "env_type": "maniskill_rlt",
        "total_num_envs": 64,
        "video_cfg": {"save_video": True, "video_base_dir": "/original/videos"},
    }
    cfg = {
        "runner": {
            "only_eval": False,
            "resume_dir": None,
            "max_epochs": 5000,
            "logger": {"log_path": "/original/run", "experiment_name": "original"},
            "per_worker_log_path": "/original/workers",
        },
        "env": {"train": deepcopy(env), "eval": deepcopy(env)},
        "algorithm": {"rlt_schedule": {"enable": True, "warmup_steps": 20000}},
        "actor": {"optim": {"lr": 0.0003}},
        "rollout": {"rlt_feature_model": {"num_steps": 5}},
        "cluster": {"num_nodes": 1},
        "weight_syncer": {"sync_interval": 1},
    }
    path = root / "resolved.yaml"
    path.write_text(yaml.safe_dump(cfg))
    receipt = {
        "stage": "stage2",
        "task": TASK,
        "config_resolved": True,
        "source": {"commit": PIN, "clean": True},
        "resolved_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dry_run": True,
        "task_learning_proven": False,
    }
    receipt_path = root / "receipt.json"
    receipt_path.write_text(json.dumps(receipt))
    spec["enactive"]["stage2_control_receipt"] = str(receipt_path)
    return spec, cfg, receipt_path


@pytest.mark.parametrize("model_config", [None, "layerwise-example", {"model": {"vision_qkv_layout": "packed"}}])
def test_stage2_preserves_learning_recipe_and_original_files(tmp_path, model_config):
    spec, original, receipt_path = control(tmp_path)
    if model_config is not None:
        spec["enactive"].update(
            model_config=model_config,
            initialization={"version": 1, "parameter_value_precision_overrides": {"generator.proj.weight": "bf16"}},
            float32_matmul_precision="high",
            mha_fastpath_enabled=True,
        )
    before = {p: p.read_bytes() for p in receipt_path.parent.iterdir()}
    output = tmp_path / "enactive"
    report = prepare_stage2(spec, output)
    cfg = yaml.safe_load((output / "stage2.yaml").read_text())
    assert cfg["training"]["output_dir"] == cfg["runner"]["logger"]["log_path"] == str(output / "results")
    assert cfg["model"]["model_path"] == spec["enactive"]["feature_checkpoint"]
    assert cfg["model"]["compute_contract"] == "checkpoint_selective_no_autocast"
    if model_config is not None:
        assert cfg["model"]["config"] == model_config
        assert cfg["model"]["initialization"] == spec["enactive"]["initialization"]
        assert cfg["model"]["float32_matmul_precision"] == "high"
        assert cfg["model"]["mha_fastpath_enabled"] is True
    else:
        assert not {"config", "float32_matmul_precision", "mha_fastpath_enabled"}.intersection(cfg["model"])
    assert cfg["env"].pop("backend") == "maniskill"
    assert cfg["algorithm"].pop("name") == "rlt_ac"
    cfg.pop("training")
    cfg.pop("model")
    for side in ("train", "eval"):
        assert cfg["env"][side]["video_cfg"]["video_base_dir"].startswith(str(output))
        cfg["env"][side]["video_cfg"]["video_base_dir"] = original["env"][side]["video_cfg"]["video_base_dir"]
    cfg["runner"]["logger"] = original["runner"]["logger"]
    cfg["runner"]["per_worker_log_path"] = original["runner"]["per_worker_log_path"]
    assert cfg == original
    assert all(p.read_bytes() == content for p, content in before.items())
    assert not report["task_learning_proven"] and not report["same_task_integration_parity_proven"]


@pytest.mark.parametrize("field,value", [("compute_precision", "bf16"), ("parameter_precision", "fp32")])
def test_matched_stage2_rejects_conflicting_global_precision(tmp_path, field, value):
    spec, _, _ = control(tmp_path)
    spec["enactive"][field] = value
    output = tmp_path / "candidate"
    with pytest.raises(ValueError, match="checkpoint-selective"):
        prepare_stage2(spec, output)
    assert not output.exists()


@pytest.mark.parametrize("damage", ["digest", "task", "revision", "unresolved", "wrong_env"])
def test_invalid_native_recipe_cannot_create_run(tmp_path, damage):
    spec, cfg, path = control(tmp_path)
    receipt = json.loads(path.read_text())
    if damage == "digest":
        receipt["resolved_sha256"] = "invalid"
    elif damage == "task":
        receipt["task"] = "LIBERO"
    elif damage == "revision":
        receipt["source"]["commit"] = "unreviewed"
    elif damage == "unresolved":
        receipt["config_resolved"] = False
    else:
        cfg["env"]["eval"]["init_params"]["id"] = "other"
        config_path = path.parent / "resolved.yaml"
        config_path.write_text(yaml.safe_dump(cfg))
        receipt["resolved_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(receipt))
    output = tmp_path / "enactive"
    with pytest.raises(ValueError):
        prepare_stage2(spec, output)
    assert not output.exists()


def test_existing_run_is_never_launched_or_overwritten(tmp_path, monkeypatch):
    spec_path, output = tmp_path / "spec.json", tmp_path / "run"
    spec_path.write_text(json.dumps(assets()))
    output.mkdir()
    evidence = output / "workflow.json"
    evidence.write_text("existing evidence")
    monkeypatch.setattr(
        sys,
        "argv",
        ["workflow", "--spec", str(spec_path), "--output", str(output)],
    )
    monkeypatch.setattr(
        "tools.ci.rlt_upstream_workflow.subprocess.run",
        lambda *args, **kwargs: pytest.fail("Existing output must not launch a subprocess"),
    )
    with pytest.raises(FileExistsError, match="new directory"):
        main()
    assert evidence.read_text() == "existing evidence"


def test_successful_process_is_not_a_learning_verdict(tmp_path, monkeypatch):
    spec = assets()
    spec_path, output = tmp_path / "spec.json", tmp_path / "run"
    spec_path.write_text(json.dumps(spec))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "workflow",
            "--spec",
            str(spec_path),
            "--output",
            str(output),
            "--arm",
            "enactive",
            "--stage",
            "stage1",
            "--dry-run",
        ],
    )

    def run(argv, *, env, check):
        assert argv[0] == spec["enactive"]["python"]
        assert env["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] == "0"
        assert env["PYTHONPATH"].split(":")[-1] == spec["original"]["upstream_root"]
        assert check is False
        output.mkdir()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("tools.ci.rlt_upstream_workflow.subprocess.run", run)
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    report = json.loads((output / "workflow.json").read_text())
    assert report["process_exit_code"] == 0 and report["dry_run"]
    assert not report["task_learning_proven"] and not report["same_task_integration_parity_proven"]
