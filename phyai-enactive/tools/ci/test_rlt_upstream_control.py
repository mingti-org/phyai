"""The original control must preserve recipe semantics and fail closed."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools.ci import rlt_upstream_control as control


@pytest.fixture
def recipe():
    return {
        "runner": {"logger": {}, "max_epochs": 5000, "max_steps": 2000, "resume_dir": None},
        "actor": {
            "model": {"model_path": "base", "openpi_data": {}, "openpi": {"use_rlt": True}},
            "optim": {"lr": 2.5e-5},
            "micro_batch_size": 8,
            "global_batch_size": 256,
        },
        "algorithm": {
            "update_epoch": 5,
            "q_weight": 1.0,
            "bc_weight": 1.0,
            "actor_weight_schedule": {
                "enable": True,
                "warmup_updates": 20000,
                "ramp_updates": 50000,
                "warmup_bc_weight": 7.0,
                "online_bc_weight": 2.5,
                "warmup_q_weight": 0.05,
                "online_q_weight": 0.45,
            },
            "rlt_schedule": {
                "enable": True,
                "warmup_min_size": 10000,
                "warmup_post_collect_updates": 30000,
                "max_updates_per_train_step": 400,
            },
        },
        "data": {},
        "cluster": {"component_placement": {"actor": "0-0", "env": "all", "rollout": "all"}},
        "rollout": {
            "rlt_feature_model": {"model_type": "openpi_rlinf", "openpi_data": {}, "openpi": {"use_rlt": True}},
            "model": {"model_type": "rlt_mlp_policy"},
            "expert_model": {"model_path": "unavailable-expert"},
        },
        "env": {
            side: {
                "rlt_policy_switch": {
                    "enable": True,
                    "task_mode": "full_task",
                    "auto_gate": {"require_grasp": True},
                    "expert_takeover": {"enable": side == "train"},
                },
                "video_cfg": {"save_video": False},
            }
            for side in ("train", "eval")
        },
    }


def options(tmp_path, stage="stage2", **extra):
    return SimpleNamespace(
        stage=stage,
        output=tmp_path / "out",
        model=tmp_path / "model",
        norm_stats=tmp_path / "norm.json",
        dataset=tmp_path / "data",
        max_steps=2000,
        max_epochs=5000,
        save_interval=1000 if stage == "stage1" else 50,
        policy=extra.get("policy"),
        actor_checkpoint=extra.get("actor_checkpoint"),
        eval_envs=256,
        seed=2026,
        devices="0-0",
    )


def test_stage1_preserves_optimizer_and_learning_recipe(recipe, tmp_path):
    args = options(tmp_path, "stage1")
    cfg = control.configure(recipe, args)
    assert cfg["actor"]["optim"] == recipe["actor"]["optim"]
    assert cfg["actor"]["model"]["openpi"] == recipe["actor"]["model"]["openpi"]
    assert cfg["actor"]["global_batch_size"] == 256
    assert cfg["actor"]["micro_batch_size"] == 8
    assert cfg["runner"]["max_steps"] == 2000
    assert cfg["runner"]["save_interval"] == 1000
    assert recipe["actor"]["model"]["model_path"] == "base"


def test_explicit_stage1_memory_override_only_changes_microbatch(recipe, tmp_path):
    args = options(tmp_path, "stage1")
    default = control.configure(recipe, args)
    args.micro_batch_size = 1
    adapted = control.configure(recipe, args)
    assert adapted["actor"]["micro_batch_size"] == 1
    assert adapted["actor"]["global_batch_size"] // (8 * adapted["actor"]["micro_batch_size"]) == 32
    adapted["actor"]["micro_batch_size"] = default["actor"]["micro_batch_size"]
    assert adapted == default
    assert recipe["actor"]["micro_batch_size"] == 8


def test_paired_stage1_preserves_native_recipe_except_explicit_rng(recipe, tmp_path):
    args = options(tmp_path, "stage1")
    default = control.configure(recipe, args)
    args.paired_rng, args.initialization_seed, args.actor_seed = True, 0, 2026
    cfg = control.configure(recipe, args)
    assert cfg.pop("paired_training_rng") == {
        "protocol": {"schema": "paired-training-rng.v1", "initialization_seed": 0, "training_seed": 2026},
        "output": str(args.output),
    }
    assert cfg["actor"].pop("seed") == 2026
    assert cfg == default


def test_deterministic_stage1_is_explicit_and_preserves_native_model_recipe(recipe, tmp_path, monkeypatch):
    args = options(tmp_path, "stage1")
    args.paired_rng, args.initialization_seed, args.actor_seed = True, 0, 2026
    baseline = control.configure(recipe, args)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args.deterministic_compute = True
    candidate = control.configure(recipe, args)
    compute = candidate["paired_training_rng"].pop("compute")
    assert compute["deterministic_algorithms"] is True
    assert compute["cublas_workspace_config"] == ":4096:8"
    assert candidate == baseline


@pytest.mark.parametrize("paired,workspace", [(False, ":4096:8"), (True, None), (True, "invalid")])
def test_deterministic_stage1_rejects_missing_protocol_before_source_or_launch(
    tmp_path,
    monkeypatch,
    paired,
    workspace,
):
    args = options(tmp_path, "stage1")
    args.min_free_gib = 0
    args.paired_rng, args.initialization_seed, args.actor_seed = paired, 0, 2026
    args.deterministic_compute = True
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    if workspace is not None:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", workspace)
    monkeypatch.setattr(control, "source_provenance", lambda *a: pytest.fail("Must reject before source reads"))
    with pytest.raises((ValueError, RuntimeError)):
        control.execute(args)
    assert not args.output.exists()


@pytest.mark.parametrize(
    "enabled,initial,training", [(True, None, 2026), (True, 0, None), (True, -1, 2026), (False, 0, 2026)]
)
def test_paired_stage1_rejects_incomplete_protocol_before_output(tmp_path, monkeypatch, enabled, initial, training):
    args = options(tmp_path, "stage1")
    args.min_free_gib = 0
    args.paired_rng, args.initialization_seed, args.actor_seed = enabled, initial, training
    monkeypatch.setattr(control, "source_provenance", lambda *args: pytest.fail("Validation must precede source reads"))
    with pytest.raises(ValueError):
        control.execute(args)
    assert not args.output.exists()


@pytest.mark.parametrize("requested", [None, 1])
def test_stage1_microbatch_cli_and_receipt(recipe, tmp_path, monkeypatch, requested):
    argv = [
        "stage1",
        "--upstream-root",
        str(tmp_path),
        "--python",
        sys.executable,
        "--output",
        str(tmp_path / "out"),
        "--model",
        str(tmp_path / "model"),
        "--norm-stats",
        str(tmp_path / "norm.json"),
        "--dataset",
        str(tmp_path / "data"),
        "--dry-run",
    ]
    if requested is not None:
        argv += ["--micro-batch-size", str(requested)]
    args = control.parser().parse_args(argv)
    assert args.micro_batch_size == requested
    monkeypatch.setattr(control, "source_provenance", lambda *a: {"test_fixture": True})
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *a, **kw: json.dumps(
            {
                "config": recipe,
                "rlinf_origin": str(tmp_path / "rlinf/__init__.py"),
                "python": sys.executable,
                "python_version": sys.version,
            }
        ),
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    assert control.execute(args) == 0
    receipt = json.loads((args.output / "receipt.json").read_text())
    config = json.loads((args.output / "control.yaml").read_text())
    assert config["actor"]["micro_batch_size"] == (requested or 8)
    assert config["actor"]["global_batch_size"] == 256
    if requested is None:
        assert receipt["variant"] == "original recipe" and "memory_override" not in receipt
    else:
        assert receipt["variant"] == "original recipe with explicit microbatch memory override"
        assert receipt["memory_override"] == {"actor.micro_batch_size": 1}
        assert receipt["batching"]["original_micro_batch_size"] == 8
        assert receipt["batching"]["effective_micro_batch_size"] == 1
        assert not receipt["batching"]["bitwise_batch_equivalence_proven"]
    assert receipt["process_exit_success"] is None and not receipt["task_learning_proven"]


@pytest.mark.parametrize("invalid", [0, -1])
def test_stage1_rejects_invalid_microbatch_before_output(tmp_path, monkeypatch, invalid):
    args = options(tmp_path, "stage1")
    args.micro_batch_size = invalid
    args.min_free_gib = 0
    monkeypatch.setattr(control, "source_provenance", lambda *a: pytest.fail("source checked before validation"))
    with pytest.raises(ValueError, match="micro-batch-size must be positive"):
        control.execute(args)
    assert not args.output.exists()


def test_stage2_is_synchronous_and_preserves_schedule(recipe, tmp_path):
    cfg = control.configure(recipe, options(tmp_path))
    assert control.RECIPES["stage2"][2].endswith("/train_embodied_agent.py")
    assert cfg["algorithm"] == recipe["algorithm"]
    assert cfg["actor"] == recipe["actor"]
    assert cfg["cluster"] == recipe["cluster"]
    assert cfg["rollout"]["expert_model"] is None
    assert not cfg["env"]["train"]["rlt_policy_switch"]["expert_takeover"]["enable"]
    assert cfg["env"]["eval"]["rlt_policy_switch"]["auto_gate"] == {"require_grasp": True}


def test_supervised_only_changes_exactly_three_q_weights(recipe, tmp_path):
    args = options(tmp_path)
    original = control.configure(recipe, args)
    args.actor_objective = "supervised_only"
    supervised = control.configure(recipe, args)
    assert supervised["algorithm"]["q_weight"] == 0.0
    for key in ("warmup_q_weight", "online_q_weight"):
        assert supervised["algorithm"]["actor_weight_schedule"][key] == 0.0
        supervised["algorithm"]["actor_weight_schedule"][key] = original["algorithm"]["actor_weight_schedule"][key]
    supervised["algorithm"]["q_weight"] = original["algorithm"]["q_weight"]
    assert supervised == original


@pytest.mark.parametrize("objective", ["q_supervised", "supervised_only"])
def test_stage2_objective_cli_and_receipt(recipe, tmp_path, monkeypatch, objective):
    args = control.parser().parse_args(
        [
            "stage2",
            "--upstream-root",
            str(tmp_path),
            "--python",
            sys.executable,
            "--output",
            str(tmp_path / "out"),
            "--model",
            str(tmp_path / "model"),
            "--norm-stats",
            str(tmp_path / "norm.json"),
            "--dry-run",
            "--actor-objective",
            objective,
        ]
    )
    monkeypatch.setattr(control, "source_provenance", lambda *a: {"test_fixture": True})
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *a, **kw: json.dumps(
            {
                "config": recipe,
                "rlinf_origin": str(tmp_path / "rlinf/__init__.py"),
                "python": sys.executable,
                "python_version": sys.version,
            }
        ),
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    assert control.execute(args) == 0
    receipt = json.loads((args.output / "receipt.json").read_text())
    cfg = json.loads((args.output / "control.yaml").read_text())
    assert receipt["actor_objective"] == objective
    assert receipt["actor_objective_weights"]["actor_weight_schedule"] == cfg["algorithm"]["actor_weight_schedule"]
    assert receipt["actor_objective_weights"]["q_weight"] == (0.0 if objective == "supervised_only" else 1.0)
    assert receipt["process_exit_success"] is None and not receipt["task_learning_proven"]


@pytest.mark.parametrize("policy", ["P0", "P1", "P2"])
def test_evaluation_uses_correct_policy_and_preserves_critical_gate(recipe, tmp_path, policy):
    actor = tmp_path / "full_weights.pt"
    cfg = control.configure(recipe, options(tmp_path, "evaluate", policy=policy, actor_checkpoint=actor))
    assert not cfg["algorithm"]["rlt_schedule"]["enable"]
    assert cfg["env"]["eval"]["video_cfg"]["save_video"]
    assert cfg["rollout"]["expert_model"] is None
    assert cfg["runner"]["only_eval"]
    if policy == "P2":
        assert cfg["runner"]["ckpt_path"] == str(actor)
        assert cfg["env"]["eval"]["rlt_policy_switch"]["enable"]
        assert cfg["env"]["eval"]["rlt_policy_switch"]["auto_gate"] == {"require_grasp": True}
        assert cfg["rollout"]["model"]["model_type"] == "rlt_mlp_policy"
    else:
        assert cfg["rollout"]["rlt_feature_model"] is None
        assert cfg["rollout"]["model"]["openpi"]["use_rlt"] == (policy == "P1")
        assert cfg["rollout"]["model"]["policy_setup"] == "panda-qpos"
        assert not cfg["env"]["eval"]["rlt_policy_switch"]["enable"]


def test_import_guard_rejects_real_enactive_import(tmp_path):
    (tmp_path / "sitecustomize.py").write_text(control.IMPORT_GUARD)
    (tmp_path / "enactive.py").write_text("raise AssertionError('must never execute')\n")
    env = {**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONNOUSERSITE": "1"}
    failed = subprocess.run(
        [sys.executable, "-s", "-c", "import enactive"], cwd=tmp_path, env=env, text=True, capture_output=True
    )
    assert failed.returncode != 0
    assert "forbids Enactive runtime imports" in failed.stderr
    assert "must never execute" not in failed.stderr


def test_full_identity_includes_dataset_payload_and_detects_change(tmp_path):
    (tmp_path / "episode.parquet").write_bytes(b"data-one")
    first = control.input_identity(tmp_path, full_hash=True)
    (tmp_path / "episode.parquet").write_bytes(b"data-two")
    second = control.input_identity(tmp_path, full_hash=True)
    assert first["full_content_verified"]
    assert first["files"][0]["sha256"] != second["files"][0]["sha256"]


def test_failed_owner_resolution_never_launches_training(recipe, tmp_path, monkeypatch):
    args = options(tmp_path)
    args.upstream_root = tmp_path
    args.python = Path(sys.executable)
    args.dry_run, args.run, args.min_free_gib = False, True, 0
    monkeypatch.setattr(control, "source_provenance", lambda *a: {"test_fixture": True})
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *a, **kw: json.dumps(
            {
                "config": recipe,
                "rlinf_origin": str(tmp_path / "rlinf/__init__.py"),
                "python": sys.executable,
                "python_version": sys.version,
            }
        ),
    )
    commands = []

    def failed(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(subprocess, "run", failed)
    assert control.execute(args) == 7
    assert len(commands) == 1 and commands[0][-3:] == ["--cfg", "job", "--resolve"]
    receipt = json.loads((args.output / "receipt.json").read_text())
    assert not receipt["runtime_admitted"] and not receipt["task_learning_proven"]
    assert receipt["process_exit_success"] is None


def test_successful_process_does_not_claim_learning(recipe, tmp_path, monkeypatch):
    args = options(tmp_path)
    args.upstream_root, args.python = tmp_path, Path(sys.executable)
    args.dry_run, args.run, args.min_free_gib = False, True, 0
    args.model.mkdir()
    args.dataset.mkdir()
    args.norm_stats.write_text("{}")
    monkeypatch.setattr(control, "source_provenance", lambda *a: {"test_fixture": True})
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *a, **kw: json.dumps(
            {
                "config": recipe,
                "rlinf_origin": str(tmp_path / "rlinf/__init__.py"),
                "python": sys.executable,
                "python_version": sys.version,
            }
        ),
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    assert control.execute(args) == 0
    receipt = json.loads((args.output / "receipt.json").read_text())
    assert receipt["process_exit_success"] and receipt["runtime_admitted"]
    assert not receipt["task_learning_proven"] and not receipt["matched_LIBERO_control"]


def test_wrong_revision_is_rejected_before_output(tmp_path, monkeypatch):
    monkeypatch.setattr(
        subprocess, "check_output", lambda cmd, **kw: str(tmp_path) if cmd[-1] == "--show-toplevel" else "wrong-commit"
    )
    with pytest.raises(ValueError, match="requires RLinf commit"):
        control.source_provenance(tmp_path, "stage2")


def test_dry_run_and_execution_are_explicit():
    with pytest.raises(SystemExit):
        control.parser().parse_args(
            [
                "stage2",
                "--upstream-root",
                "/src",
                "--python",
                "/python",
                "--output",
                "/out",
                "--model",
                "/model",
                "--norm-stats",
                "/norm",
            ]
        )
