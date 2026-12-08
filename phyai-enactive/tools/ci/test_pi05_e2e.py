"""Independent source/data identity checks for the real GPU canary."""

import json
from pathlib import Path
from argparse import Namespace
from copy import deepcopy

import pytest

from tools.ci.pi05_e2e import (
    RECIPES,
    SEED,
    check_baseline,
    check_learning,
    check_task_learning,
    checkpoint_digest,
    run,
    verify_sample_order,
    write_configs,
)


def test_initializer_identity_binds_weights_and_normalization_but_not_logs(tmp_path, monkeypatch):
    monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH", raising=False)
    (tmp_path / "model.safetensors").write_bytes(b"first weights")
    (tmp_path / "normalization.json").write_text('{"scale": 1}')
    (tmp_path / "config.json").write_text(json.dumps({"prompt_path": "prompt.py"}))
    (tmp_path / "prompt.py").write_text('PROMPT = "Task: {instruction}"\n')
    before = checkpoint_digest(tmp_path)
    (tmp_path / "conversion.log").write_text("diagnostic output")
    assert checkpoint_digest(tmp_path) == before
    (tmp_path / "normalization.json").write_text('{"scale": 2}')
    assert checkpoint_digest(tmp_path) != before
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no portable"):
        checkpoint_digest(Path(tmp_path / "empty"))


def test_checkpoint_identity_binds_nested_portable_assets_and_excludes_training_snapshots(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "config.json").write_text(json.dumps({"prompt_path": "prompt.py"}))
    (tmp_path / "prompt.py").write_text('PROMPT = "Task: {instruction}"\n')
    (tmp_path / "tokenizer").mkdir()
    vocabulary = tmp_path / "tokenizer/vocab.txt"
    vocabulary.write_text("first vocabulary")
    before = checkpoint_digest(tmp_path)
    (tmp_path / "checkpoint-4").mkdir()
    (tmp_path / "checkpoint-4/optimizer.json").write_text('{"training": "state"}')
    assert checkpoint_digest(tmp_path) == before
    vocabulary.write_text("changed vocabulary")
    assert checkpoint_digest(tmp_path) != before


def test_checkpoint_identity_binds_resolved_prompt_contents_without_its_location(tmp_path, monkeypatch):
    import shutil

    monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH", raising=False)
    first, second = tmp_path / "first", tmp_path / "relocated"
    first.mkdir()
    (first / "model.safetensors").write_bytes(b"same weights")
    (first / "config.json").write_text(json.dumps({"prompt_path": "prompt.py"}))
    (first / "prompt.py").write_text('PROMPT = "Task: {instruction}"\n')
    shutil.copytree(first, second)
    original = checkpoint_digest(first)
    assert checkpoint_digest(second) == original
    (second / "prompt.py").write_text('PROMPT = "Task: {instruction}, State: {state}"\n')
    assert checkpoint_digest(second) != original
    # Select the same prompt through the production override. Its filesystem
    # location does not change identity; its actual content does.
    monkeypatch.setenv("ENACTIVE_SIM_PROMPT_PATH", str(first / "prompt.py"))
    assert checkpoint_digest(second) == original
    monkeypatch.setenv("ENACTIVE_SIM_PROMPT_PATH", str(second / "prompt.py"))
    assert checkpoint_digest(first) != original


def test_checkpoint_identity_rejects_missing_prompt_instead_of_hashing_an_incomplete_contract(tmp_path, monkeypatch):
    monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH", raising=False)
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    with pytest.raises(ValueError, match="must declare a prompt"):
        checkpoint_digest(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"prompt_path": "missing-prompt.py"}))
    with pytest.raises(FileNotFoundError, match="Checkpoint prompt does not exist"):
        checkpoint_digest(tmp_path)


def test_sampler_order_is_checked_against_independent_manifest(tmp_path):
    selection = {"samples": [{"episode_index": 1272, "frame_index": i} for i in range(8)]}
    for rank in range(2):
        rows = [{"step": step + 1, "samples": [selection["samples"][step * 2 + rank]]} for step in range(4)]
        (tmp_path / f"training-trace-rank{rank}.json").write_text(json.dumps(rows))
    verify_sample_order(tmp_path, selection)
    path = tmp_path / "training-trace-rank1.json"
    rows = json.loads(path.read_text())
    rows[0]["samples"][0]["episode_index"] = 1273
    path.write_text(json.dumps(rows))
    with pytest.raises(AssertionError, match="fixed manifest"):
        verify_sample_order(tmp_path, selection)


@pytest.mark.parametrize("changed", ["loss", "closed_loop", "initializer_sha256"])
def test_independent_baseline_rejects_regression_shared_by_both_runs(changed):
    import copy

    measurements = {
        "initializer_sha256": "reviewed",
        "seed": 7,
        "environment": {},
        "dataset_files": {},
        "gpu": "H800",
        "loss": [0.1, 0.05],
        "grad_norm": [0.2, 0.1],
        "open_loop": {"normalized_mae": 0.1},
        "closed_loop": {"fixed-task": True},
    }
    baseline = {
        "measurements": measurements,
        "tolerances": {name: {"abs_tol": 1e-5, "rel_tol": 1e-4} for name in ("loss", "grad_norm", "open_loop")},
    }
    actual = copy.deepcopy(measurements)
    assert check_baseline(actual, baseline)["passed"]
    actual[changed] = {"loss": [0.5, 0.4], "closed_loop": {"fixed-task": False}, "initializer_sha256": "different"}[
        changed
    ]
    with pytest.raises(AssertionError):
        check_baseline(actual, baseline)


def _learning_probe():
    def checkpoint(losses):
        return {
            "mean_loss": sum(losses) / len(losses),
            "mean_valid_action_loss": sum(losses) / len(losses),
            "batches": [
                {"batch_sha256": f"batch-{index}", "loss": loss, "valid_action_loss": loss}
                for index, loss in enumerate(losses)
            ],
        }

    return {"checkpoints": [checkpoint([1.0, 3.0]), checkpoint([0.5, 1.5]), checkpoint([1.0, 3.0])]}


def test_random_learning_requires_a_fixed_input_improvement_with_unchanged_control():
    result = check_learning(_learning_probe())
    assert result["passed"]
    assert result["relative_loss_decrease"] == 0.5
    assert result["zero_lr_loss"] == result["initial_loss"]


@pytest.mark.parametrize("mutation", ["no_learning", "too_small", "control_changes", "different_batch", "nonfinite"])
def test_learning_gate_rejects_false_evidence(mutation):
    probe = _learning_probe()
    initial, trained, control = probe["checkpoints"]
    if mutation == "no_learning":
        trained.update(initial)
    elif mutation == "too_small":
        trained["mean_loss"] = initial["mean_loss"] * 0.995
    elif mutation == "control_changes":
        control["batches"][0]["loss"] += 0.1
    elif mutation == "different_batch":
        trained["batches"][0]["batch_sha256"] = "changed-noise"
    else:
        trained["mean_loss"] = float("nan")
    with pytest.raises(AssertionError):
        check_learning(probe)


def test_learning_gate_rejects_improvement_only_in_padded_action_dimensions():
    probe = _learning_probe()
    probe["checkpoints"][1]["mean_valid_action_loss"] = probe["checkpoints"][0]["mean_valid_action_loss"]
    with pytest.raises(AssertionError, match="padded action dimensions"):
        check_learning(probe)


def test_learning_recipe_is_opt_in_and_keeps_the_smoke_contract(tmp_path):
    import yaml

    assert RECIPES["smoke"] == {
        "steps": 4,
        "split_step": 2,
        "batch_size": 1,
        "shuffle": False,
        "learning_rate": 1e-5,
        "warmup_steps": 0,
        "episode_offset": 0,
        "episodes": 2,
        "trials_per_task": 2,
    }
    assert (RECIPES["learning"]["steps"], RECIPES["learning"]["split_step"]) == (8192, 4096)
    for recipe in ("smoke", "learning"):
        paths = write_configs(tmp_path, tmp_path / "train", recipe=recipe)
        model, runtime, data = [yaml.safe_load(path.read_text()) for path in paths]
        assert runtime["runtime"]["expected_global_batch_size"] == 2 * RECIPES[recipe]["batch_size"]
        assert data["shuffle"] is RECIPES[recipe]["shuffle"]
        assert "understander_state_prompt_dims" not in model["model"]
        if recipe == "learning":
            assert runtime["runtime"]["prompt_path"].endswith("openpi_pi05_state_instruction.py")
            assert runtime["runtime"]["objectives"] == {"action": 1.0}
            assert runtime["training"]["lr_scheduler_type"] == "constant_with_warmup"
            assert runtime["training"]["warmup_steps"] == 20
            assert runtime["training"]["dataloader_drop_last"] is True
            assert data["seed"] == SEED
        else:
            assert runtime["runtime"]["prompt_path"].endswith("openpi_pi05_instruction.py")
            assert runtime["training"]["lr_scheduler_type"] == "constant"


def test_learning_requires_random_initialization_and_a_reviewed_baseline(tmp_path, monkeypatch):
    import tools.ci.pi05_e2e as runner

    monkeypatch.setattr(runner, "BASELINE", tmp_path / "baseline.json")
    with pytest.raises(ValueError, match="initialization random"):
        run(Namespace(recipe="learning", initialization="pretrained"))
    with pytest.raises(FileNotFoundError, match="reviewed measured baseline"):
        run(Namespace(recipe="learning", initialization="random", record_baseline=None))


@pytest.mark.parametrize("recipe", ["smoke", "learning"])
def test_runner_enables_http_state_gate_only_for_trained_learning_exports(tmp_path, monkeypatch, recipe):
    import tools.ci.pi05_e2e as runner
    import tools.ci.pi05_e2e_assets as assets_module

    normalization = tmp_path / "normalization.json"
    normalization.write_text(json.dumps({"norm_stats": {"state": {}, "actions": {}}}))
    assets = {
        "files": {},
        "normalization": {"path": str(normalization)},
        "splits": {name: {"root": str(tmp_path / name)} for name in ("train", "heldout", "external_holdout")},
    }
    monkeypatch.setattr(assets_module, "prepare_assets", lambda *a, **kw: assets)
    monkeypatch.setattr(assets_module, "prepare_learning_assets", lambda *a, **kw: assets)
    monkeypatch.setattr(assets_module, "verify_libero_environment", lambda *a: {})
    monkeypatch.setattr(runner, "checkpoint_digest", lambda path: "fixed")
    monkeypatch.setattr(runner, "source_digest", lambda: "fixed")
    monkeypatch.setattr(runner, "verify_sample_order", lambda *a, **kw: {})
    monkeypatch.setattr(runner, "check_control_training", lambda *a, **kw: {})
    evaluations = {}

    class EvaluationsSubmitted(Exception):
        pass

    def subprocess_run(command, **kwargs):
        stage = Path(kwargs["stdout"].name).stem
        if stage == "train-full":
            checkpoint = Path(command[command.index("--output") + 1])
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text(json.dumps({"prompt_path": "openpi_pi05_state_instruction.py"}))
        if stage in {"random-initialization", "probe-learning"}:
            artifact = Path(command[command.index("--output") + 1])
            artifact.mkdir()
            name, content = (
                ("initialization.json", {})
                if stage == "random-initialization"
                else ("loss-probe.json", _learning_probe())
            )
            (artifact / name).write_text(json.dumps(content))
        if stage.startswith("evaluate-"):
            evaluations[stage.removeprefix("evaluate-")] = command
            if stage == "evaluate-resumed":
                raise EvaluationsSubmitted
        return Namespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", subprocess_run)
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **kw: "fixed")
    args = Namespace(
        recipe=recipe,
        initialization="random",
        record_baseline=tmp_path / "candidate-baseline.json",
        output=tmp_path / "run",
        checkpoint=tmp_path / "initializer",
        checkpoint_sha256="fixed",
        assets=None,
        libero_root=tmp_path / "sdk",
        libero_python=tmp_path / "python",
    )
    with pytest.raises(EvaluationsSubmitted):
        run(args)
    assert set(evaluations) == {"initial", "full", "resumed"}
    for stage, command in evaluations.items():
        assert ("--require-state-response" in command) is (recipe == "learning" and stage != "initial")
        start = command.index("--sample-indices") + 1
        stop = command.index("--libero-root")
        expected = list(range(0, 85, 5)) if recipe == "learning" else [0, 10, 20]
        assert list(map(int, command[start:stop])) == expected
        if recipe == "learning":
            assert command[command.index("--open-loop-horizon") + 1] == "5"
        else:
            assert "--open-loop-horizon" not in command


@pytest.fixture
def shuffled_traces(tmp_path, monkeypatch):
    from torch.utils.data import DataLoader, DistributedSampler

    monkeypatch.setitem(RECIPES, "learning", {**RECIPES["learning"], "steps": 12, "split_step": 6, "batch_size": 2})
    samples = [{"episode_index": episode, "frame_index": frame} for episode in (1272, 1275, 1282) for frame in range(8)]
    selection = {"episode_ids": [1272, 1275, 1282], "frames": 24}
    files = {f"data/chunk-001/episode_{episode:06d}.parquet": {"frames": 8} for episode in selection["episode_ids"]}
    for rank in range(2):
        sampler = DistributedSampler(
            range(len(samples)), num_replicas=2, rank=rank, shuffle=True, seed=SEED, drop_last=True
        )
        loader = DataLoader(range(len(samples)), batch_size=2, sampler=sampler, drop_last=True)
        rows = []
        for epoch in range(2):
            sampler.set_epoch(epoch)
            for indices in loader:
                rows.append({"step": len(rows) + 1, "samples": [samples[index] for index in indices.tolist()]})
        for name, selected in (("full", rows), ("prefix", rows[:6]), ("resumed", rows[6:])):
            root = tmp_path / name
            root.mkdir(exist_ok=True)
            (root / f"training-trace-rank{rank}.json").write_text(json.dumps(selected))
    return tmp_path, selection, files


def test_learning_sampler_proves_complete_manifest_and_fresh_resume_order(shuffled_traces):
    root, selection, files = shuffled_traces
    full = verify_sample_order(root / "full", selection, recipe="learning", source_files=files)
    resumed = verify_sample_order(
        root / "prefix", selection, continuation=root / "resumed", recipe="learning", source_files=files
    )
    assert full == resumed
    assert full["samples_consumed"] == 48
    assert full["unique_frames"] == full["eligible_frames"] == 24
    assert len(full["sha256"]) == 64


@pytest.mark.parametrize("changed", ["heldout_episode", "frame_out_of_range", "batch", "budget", "order", "manifest"])
def test_learning_sampler_rejects_subset_contamination_or_budget_drift(shuffled_traces, changed):
    root, selection, files = shuffled_traces
    path = root / "full/training-trace-rank0.json"
    rows = json.loads(path.read_text())
    if changed == "heldout_episode":
        rows[0]["samples"][0]["episode_index"] = 1273
    elif changed == "frame_out_of_range":
        rows[0]["samples"][0]["frame_index"] = 8
    elif changed == "batch":
        rows[0]["samples"].pop()
    elif changed == "budget":
        rows.pop()
    elif changed == "order":
        rows[0]["samples"], rows[1]["samples"] = rows[1]["samples"], rows[0]["samples"]
    else:
        selection["frames"] += 1
    path.write_text(json.dumps(rows))
    with pytest.raises(AssertionError):
        verify_sample_order(root / "full", selection, recipe="learning", source_files=files)


def _task_evaluations():
    import numpy as np
    from tools.ci.pi05_e2e_evaluation import action_metrics

    source = "data/chunk-001/episode_001273.parquet"
    assets = {
        "splits": {"external_holdout": {"episode_ids": [1273], "frames": 85}},
        "files": {source: {"sha256": "pinned"}},
    }
    evaluations = []
    for prediction, success in ((2.5, False), (1.1, True)):
        samples = [
            {
                "sample_id": f"episode-001273:frame-{frame:06d}",
                "prediction": [[prediction] * 7 for _ in range(5)],
                "target": [[1.0] * 7 for _ in range(5)],
            }
            for frame in range(0, 85, 5)
        ]
        evaluations.append(
            {
                "settings": {
                    "seed": SEED,
                    "sample_indices": list(range(0, 85, 5)),
                    "open_loop_horizon": 5,
                    "inference_steps": 10,
                    "execute_horizon": 5,
                    "max_steps": 220,
                    "suite": "libero_spatial",
                    "episode_offset": 40,
                    "episodes": 10,
                    "trials_per_task": 50,
                },
                "open_loop": {
                    "sample_ids": [sample["sample_id"] for sample in samples],
                    "samples": samples,
                    "source_files_sha256": {source: "pinned"},
                    "quantile_ranges": [2.0] * 7,
                    "repeat_exact": True,
                    "metrics": action_metrics(np.full((85, 7), prediction), np.ones((85, 7)), np.full(7, 2.0)),
                },
                "closed_loop": {
                    "episodes": [
                        {
                            "episode_id": f"libero_spatial:task-00:trial-{trial:02d}",
                            "success": success and trial == 40,
                            "action_trace_sha256": "trace",
                            "termination_info": {},
                        }
                        for trial in range(40, 50)
                    ]
                },
            }
        )
    evaluations[1]["open_loop"]["state_response"] = {"passed": True}
    return *evaluations, assets


def test_task_learning_requires_actual_strict_open_and_closed_loop_gains():
    initial, trained, assets = _task_evaluations()
    result = check_task_learning(initial, trained, assets)
    assert result["proven"]
    assert all(result["checks"].values())
    assert result["native_successes"]["candidate"] == 1


@pytest.mark.parametrize("changed", ["all_failed", "zero_predictor", "lost_success", "equal_actions"])
def test_task_learning_rejects_reproducible_but_unlearned_behavior(changed):
    initial, trained, assets = _task_evaluations()
    if changed == "all_failed":
        trained["closed_loop"]["episodes"][0]["success"] = False
    elif changed == "lost_success":
        initial["closed_loop"]["episodes"][1]["success"] = True
    else:
        for sample in trained["open_loop"]["samples"]:
            sample["prediction"] = [[0.0 if changed == "zero_predictor" else 2.5] * 7 for _ in range(5)]
    assert not check_task_learning(initial, trained, assets)["proven"]


@pytest.mark.parametrize("state_response", [None, {"passed": False}, {"passed": "true"}])
def test_task_learning_requires_trained_state_response_but_not_random_control(state_response):
    initial, trained, assets = _task_evaluations()
    assert "state_response" not in initial["open_loop"]
    if state_response is None:
        trained["open_loop"].pop("state_response")
    else:
        trained["open_loop"]["state_response"] = state_response
    result = check_task_learning(initial, trained, assets)
    assert not result["proven"]
    assert not result["checks"]["state_response"]


@pytest.mark.parametrize(
    "changed",
    [
        "settings",
        "target",
        "source",
        "scale",
        "sample_id",
        "native_id",
        "early_only",
        "short_horizon",
        "partial_episode",
    ],
)
def test_task_learning_rejects_changed_evaluation_inputs(changed):
    initial, trained, assets = _task_evaluations()
    if changed == "settings":
        trained["settings"]["seed"] += 1
    elif changed == "target":
        trained["open_loop"]["samples"][0]["target"][0][0] += 1
    elif changed == "source":
        trained["open_loop"]["source_files_sha256"] = {"another": "source"}
    elif changed == "scale":
        trained["open_loop"]["quantile_ranges"][0] = 3.0
    elif changed == "sample_id":
        trained["open_loop"]["samples"][0]["sample_id"] = "training-frame"
    elif changed == "early_only":
        for evaluation in (initial, trained):
            evaluation["settings"]["sample_indices"] = [0, 10, 20]
    elif changed == "short_horizon":
        for evaluation in (initial, trained):
            for sample in evaluation["open_loop"]["samples"]:
                sample["prediction"] = sample["prediction"][:1]
                sample["target"] = sample["target"][:1]
    elif changed == "partial_episode":
        assets["splits"]["external_holdout"]["frames"] = 100
    else:
        trained["closed_loop"]["episodes"][0]["episode_id"] = "development-trial"
    with pytest.raises(ValueError):
        check_task_learning(initial, trained, assets)


@pytest.mark.parametrize("changed", [None, "weight", "action_min", "traj_min"])
def test_zero_lr_preparation_verifies_only_owned_normalization_changes(tmp_path, changed):
    import torch
    from safetensors.torch import save_file
    from tools.ci.pi05_e2e_training import _compare_weights

    source, control = tmp_path / "source", tmp_path / "control"
    source.mkdir()
    control.mkdir()
    weights = {
        "weight": torch.ones(3),
        "generator.flow_model.action_min": torch.zeros(4),
        "generator.flow_model.action_max": torch.ones(4),
        "generator.flow_model.traj_min": torch.zeros(2, 4),
    }
    save_file(weights, source / "model.safetensors")
    prepared = deepcopy(weights)
    prepared["generator.flow_model.action_min"] = torch.full((4,), -2.0)
    prepared["generator.flow_model.action_max"] = torch.full((4,), 3.0)
    if changed:
        prepared[changed if changed == "weight" else f"generator.flow_model.{changed}"] += 0.1
    save_file(prepared, control / "model.safetensors")
    stats = {"action": {"q01": [-2.0] * 7, "q99": [3.0] * 7}}
    if changed:
        with pytest.raises(AssertionError, match=changed):
            _compare_weights(source, control, atol=0, rtol=0, prepared_norm_stats=stats)
    else:
        assert _compare_weights(source, control, atol=0, rtol=0, prepared_norm_stats=stats)["max_abs_difference"] == 0
        with pytest.raises(AssertionError, match="action_"):
            _compare_weights(source, control, atol=0, rtol=0)
