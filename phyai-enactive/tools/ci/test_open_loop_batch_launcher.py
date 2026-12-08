from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from enactive.core.common.navigation_normalization import NavigationNormalization
from enactive.evaluation.open_loop.batch import _compute_sample_metrics
from tools.ci.test_isaac_matrix_pose import write_source
from tools.ci.test_open_loop_metrics_contract import _stats
from tools.ci.test_policy_loader_contract import _write_policy
from tools.ci.test_task_navigation_normalization import pair


@pytest.mark.parametrize(
    ("arguments", "status", "message"),
    [
        (["--help"], 0, "Evaluate trained Enactive checkpoints."),
        (["--batch_eval", "--help"], 0, "Multi-GPU eval for Enactive trained data"),
        (["--batch-eval"], 2, "unrecognized arguments: --batch-eval"),
    ],
)
def test_open_loop_entrypoint_validates_arguments_before_checkpoint_resolution(tmp_path, arguments, status, message):
    repo = Path(__file__).resolve().parents[2]
    checkpoint = tmp_path / "incomplete-checkpoint"
    checkpoint.mkdir()
    result = subprocess.run(
        [sys.executable, str(repo / "scripts/entrypoints/eval/eval_trained_data.py"), *arguments],
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(repo), "EVAL_MODEL_PATH": str(checkpoint)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == status, result.stderr
    assert message in (result.stderr if status else result.stdout)


@pytest.fixture
def batch_case(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    _write_policy(checkpoint, config={"visual_memory": {"type": "native", "history": {
        "num_frames": 3, "interval_seconds": 0.1, "views": ["front"], "sampling": {"mode": "latest"},
    }}})
    metadata = checkpoint / "vla_metadata.json"
    metadata.write_text("{}", encoding="utf-8")
    normalization = checkpoint / "normalization.json"
    normalization.write_text(json.dumps(NavigationNormalization((("tracking", pair()),)).to_dict()), encoding="utf-8")
    dataset = tmp_path / "data.yaml"
    dataset.write_text(yaml.safe_dump({
        "action_horizon": 4, "traj_align_length_m": -1, "shuffle": False,
        "datasets": [{"adapter": "isaac_matrix_pose", "navigation_task": "tracking", "path": str(tmp_path / "source")}],
    }), encoding="utf-8")
    output = tmp_path / "eval"
    prompt = Path(__file__).resolve().parents[2] / "scripts/configs/prompts/nothink.py"
    for name, path in {
        "EVAL_MODEL_PATH": checkpoint,
        "EVAL_METADATA_PATH": metadata,
        "EVAL_METADATA_CONFIG_PATH": dataset,
        "EVAL_NORMALIZATION_PATH": normalization,
        "EVAL_PROMPT_PATH": prompt,
        "EVAL_OUTPUT_DIR": output,
    }.items():
        monkeypatch.setenv(name, str(path))
    monkeypatch.delenv("EVAL_SAMPLE_INDICES", raising=False)

    from scripts.entrypoints.eval import eval_trained_data as launcher

    monkeypatch.setattr(launcher.torch.cuda, "device_count", lambda: 1)

    def launch(spawn, *, samples, seed=42):
        monkeypatch.setattr(launcher.mp, "spawn", spawn)
        launcher.main([
            "--batch_eval", "--num_gpus", "1", "--no_save_plots",
            "--num_samples", str(samples), "--seed", str(seed),
        ])

    return launch, output


@pytest.mark.parametrize("arguments", [[], ["--batch_eval"]], ids=["single", "batch"])
def test_navigation_open_loop_rejects_joint_position_options(batch_case, monkeypatch, arguments):
    from scripts.entrypoints.eval import eval_trained_data as launcher

    _, output = batch_case
    monkeypatch.setenv("EVAL_INFERENCE_RUNTIME", "missing.yaml")
    monkeypatch.setenv("EVAL_ACTION_CHUNKING", "rtc")
    monkeypatch.setenv("EVAL_RTC_STRATEGY", "trained-prefix")
    with pytest.raises(ValueError, match=r"A joint-position checkpoint is required for .*--inference-runtime.*--rtc-strategy"):
        launcher.main(arguments)
    assert not output.exists()


def test_batch_launcher_rejects_missing_cuda_before_creating_report(batch_case, monkeypatch):
    from scripts.entrypoints.eval import eval_trained_data as launcher

    _, output = batch_case
    monkeypatch.setattr(launcher.torch.cuda, "device_count", lambda: 0)
    with pytest.raises(RuntimeError, match="requires at least one available CUDA GPU"):
        launcher.main(["--batch_eval"])
    assert not output.exists()


def _write_rank_result(config, *, stats, samples):
    (Path(config["output_dir"]) / "partial_0.json").write_text(json.dumps({
        "completed_run_id": config.get("run_id"),
        "visual_memory_history_resolution": {},
        "metrics_stats": stats,
        "sample_logs": samples,
    }), encoding="utf-8")


def _score_identical_trajectories(_worker, *, args, nprocs, join, goal_references=None):
    world_size, indices, config = args
    assert world_size == nprocs == 1 and join
    stats = _stats()
    samples = []
    trajectory = np.array([[[0.25, 0, 0, 0], [0.25, 0, 0, 0]]], dtype=np.float32)
    for index in indices:
        log, _, _ = _compute_sample_metrics(
            SimpleNamespace(trajectory_representation="step_delta", infer_generate=goal_references is not None),
            stats,
            {"pred_denorm_np": trajectory, "gt_denorm_np": trajectory,
             "discrete_action_pred_np": None, "discrete_action_gt_np": None},
            0, real_idx=index, instruction="move forward", predicted_understander_goal=None,
            gt_goal_str=(goal_references or {}).get(index), gt_summary="", generated_summary="",
            understander_state=np.zeros(4), generator_state=np.zeros(4),
        )
        samples.append(log)
    _write_rank_result(config, stats=stats, samples=samples)


def test_batch_launcher_preflights_canonical_data_with_checkpoint_history(batch_case, tmp_path):
    write_source(tmp_path / "source")
    launch, output = batch_case
    launch(_score_identical_trajectories, samples=1)
    assert json.loads((output / "eval_indices.json").read_text(encoding="utf-8"))["indices"] == [0]


def test_batch_launcher_resolves_metadata_path_whitespace(batch_case, monkeypatch, tmp_path):
    write_source(tmp_path / "source")
    launch, output = batch_case
    metadata_config = os.environ["EVAL_METADATA_CONFIG_PATH"]
    monkeypatch.setenv("EVAL_METADATA_PATH", "  ")
    monkeypatch.setenv("EVAL_METADATA_CONFIG_PATH", f"  {metadata_config}  ")

    launch(_score_identical_trajectories, samples=1)

    assert json.loads((output / "eval_indices.json").read_text(encoding="utf-8"))["indices"] == [0]


def test_batch_launcher_preflights_only_the_overridden_dataset(batch_case, tmp_path, monkeypatch):
    selected = tmp_path / "selected"
    write_source(selected)
    monkeypatch.setenv("EVAL_DATASET_PATH", str(selected))
    launch, output = batch_case

    def check_dataset(worker, *, args, nprocs, join):
        assert [entry["path"] for entry in args[2]["resolved_dataset_config"]["datasets"]] == [str(selected)]
        _score_identical_trajectories(worker, args=args, nprocs=nprocs, join=join)

    launch(check_dataset, samples=1)
    assert (output / "inference_metrics_detailed.txt").is_file()


@pytest.fixture
def batch_output_case(batch_case, monkeypatch):
    from enactive.data import vla

    monkeypatch.setattr(
        vla, "build_vla_data", lambda **_kwargs: SimpleNamespace(train_dataset=range(4), data_kind="trajectory"),
    )
    return batch_case


def test_batch_launcher_passes_context_mix_to_workers(batch_output_case, monkeypatch):
    launch, _ = batch_output_case
    monkeypatch.setenv("EVAL_CONTEXT_MIX", "cot_only=1.0")

    def check_context_mix(worker, *, args, nprocs, join):
        assert args[2]["context_mix_override"] == "cot_only=1.0"
        _score_identical_trajectories(worker, args=args, nprocs=nprocs, join=join)

    launch(check_context_mix, samples=1)


def test_batch_launcher_records_worker_sample_order_and_seed(batch_output_case, monkeypatch):
    launch, output = batch_output_case
    monkeypatch.setenv("EVAL_SAMPLE_INDICES", "3,1")

    def check_assignment(worker, *, args, nprocs, join):
        assert args[1] == [3, 1]
        assert args[2].get("seed") == 73
        _score_identical_trajectories(worker, args=args, nprocs=nprocs, join=join)

    launch(check_assignment, samples=2, seed=73)
    assert json.loads((output / "eval_indices.json").read_text(encoding="utf-8")) == {
        "seed": 73, "indices": [3, 1],
    }


def test_batch_summary_distinguishes_unavailable_metrics_from_measured_zero(batch_output_case):
    launch, output = batch_output_case
    report_path = output / "inference_metrics_detailed.txt"
    launch(_score_identical_trajectories, samples=0)
    empty = report_path.read_text(encoding="utf-8")
    assert "Total Samples Tested: 0" in empty
    assert "Average Displacement Error (ADE):  N/A" in empty
    assert "Final Displacement Error (FDE):    N/A" in empty
    assert "Trajectory Endpoint Success Rate:  N/A" in empty
    assert "Median  Length Ratio (Pred/GT):    N/A" in empty
    assert "Geometry failure buckets" not in empty

    launch(_score_identical_trajectories, samples=1)
    scored = report_path.read_text(encoding="utf-8")
    assert "Total Samples Tested: 1" in scored
    assert "Average Displacement Error (ADE):  0.0000 m" in scored
    assert "Final Displacement Error (FDE):    0.0000 m" in scored
    assert "Trajectory Endpoint Success Rate:  100.00%" in scored
    assert "Average Goal Distance Error:       N/A" in scored
    assert "Goal Prediction Success Rate:      N/A" in scored


def test_batch_goal_rates_use_samples_with_reference_goals(batch_output_case):
    launch, output = batch_output_case

    def score(worker, *, args, nprocs, join):
        _score_identical_trajectories(
            worker, args=args, nprocs=nprocs, join=join,
            goal_references={0: "longitudinal: 50 cm forward; lateral: 0 cm left; vertical: 0 cm up;"},
        )

    launch(score, samples=2)
    report = (output / "inference_metrics_detailed.txt").read_text(encoding="utf-8")
    assert "Total Samples Tested: 2" in report
    assert "Goal References:      1" in report
    assert "Valid Goal Parses:    0" in report
    assert "Projectable Goals:    1" in report
    assert "Goal Prediction Success Rate:      0.00%" in report
    assert "Actual Goal Reaching Rate:  100.00%" in report
    assert "Better or Equal to Teacher:  100.00%" in report


def test_batch_rerun_requires_fresh_completed_worker_output(batch_output_case):
    launch, output = batch_output_case
    report_path = output / "inference_metrics_detailed.txt"
    partial_path = output / "partial_0.json"
    launch(_score_identical_trajectories, samples=1)
    stale_partial = partial_path.read_text(encoding="utf-8")
    assert "Final Displacement Error (FDE):    0.0000 m" in report_path.read_text(encoding="utf-8")
    joint_report_path = output / "open_loop_metrics.json"
    joint_report_path.write_text('{"samples": []}', encoding="utf-8")
    stale_plot = output / "sample_0010.png"
    stale_plot.touch()

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        launch(interrupt, samples=2)
    assert json.loads((output / "eval_indices.json").read_text(encoding="utf-8"))["indices"] == [0, 3]
    assert not report_path.exists()
    assert not partial_path.exists()
    assert not joint_report_path.exists()
    assert not stale_plot.exists()

    def stale_worker(*_args, **_kwargs):
        partial_path.write_text(stale_partial, encoding="utf-8")

    with pytest.raises(RuntimeError, match="worker 0 did not finish"):
        launch(stale_worker, samples=2)
    assert not report_path.exists()

    launch(_score_identical_trajectories, samples=2)
    recovered = report_path.read_text(encoding="utf-8")
    assert "Total Samples Tested: 2" in recovered
    assert recovered.count("\nSample 0:") == 1
    assert recovered.count("\nSample 3:") == 1


def test_single_launcher_does_not_publish_an_interrupted_report(batch_output_case, monkeypatch):
    from scripts.entrypoints.eval import eval_trained_data as launcher

    launch, output = batch_output_case
    launch(_score_identical_trajectories, samples=1)
    report_path = output / "inference_metrics_detailed.txt"
    assert "Total Samples Tested: 1" in report_path.read_text(encoding="utf-8")
    joint_report_path = output / "open_loop_metrics.json"
    joint_report_path.write_text('{"samples": []}', encoding="utf-8")
    stale_joint_plot = output / "sample_000010.gif"
    stale_joint_plot.touch()
    user_plot = output / "sample_preview.png"
    user_plot.touch()
    notes_path = output / "partial_notes.json"
    notes_path.write_text("{}", encoding="utf-8")

    runtime = SimpleNamespace(
        trajectory_representation="step_delta", infer_generate=False, runtime_context_mix="none=1.0",
        visual_memory_history_resolution={},
    )
    monkeypatch.setenv("EVAL_DEVICE", "cpu")
    monkeypatch.setenv("EVAL_SEED", "73")
    monkeypatch.setenv("EVAL_NUM_SAMPLES", "0")
    monkeypatch.setattr(launcher, "single_load_model", lambda _settings: (runtime, str(output)))
    monkeypatch.setattr(
        launcher, "_single_build_dataloader", lambda *_args: torch.utils.data.DataLoader(range(4)),
    )

    def interrupt_summary(_runtime, _settings, _stats, _geometry, _summary, path, _has_text):
        with Path(path).open("a", encoding="utf-8") as report:
            report.write("FINAL EVALUATION SUM")
            raise OSError("fixture interrupted summary write")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(launcher, "_single_write_final_summary", interrupt_summary)
        with pytest.raises(OSError, match="interrupted summary write"):
            launcher.main([])

    assert not report_path.exists()
    assert not (output / "eval_indices.json").exists()
    assert not (output / "partial_0.json").exists()
    assert not joint_report_path.exists()
    assert not stale_joint_plot.exists()
    assert user_plot.is_file()
    assert notes_path.read_text(encoding="utf-8") == "{}"

    launcher.main([])
    report = report_path.read_text(encoding="utf-8")
    assert report.startswith("Inference Detailed Metrics Log\n")
    assert "Seed: 73\n" in report
    assert report.count("FINAL EVALUATION SUMMARY") == 1
    assert "FINAL EVALUATION SUMMARY  (Total: 0" in report


def test_single_launcher_rejects_an_incomplete_selected_stream(batch_case, monkeypatch):
    from scripts.entrypoints.eval import eval_trained_data as launcher

    class ShortStream(torch.utils.data.IterableDataset):
        def __len__(self):
            return 3

        def __iter__(self):
            return iter(())

    _, output = batch_case
    output.mkdir()
    runtime = SimpleNamespace(
        trajectory_representation="step_delta", infer_generate=False, runtime_context_mix="none=1.0",
        visual_memory_history_resolution={},
    )
    monkeypatch.setenv("EVAL_DEVICE", "cpu")
    monkeypatch.setenv("EVAL_NUM_SAMPLES", "3")
    monkeypatch.setattr(launcher, "single_load_model", lambda _settings: (runtime, str(output)))
    monkeypatch.setattr(
        launcher, "_single_build_dataloader", lambda *_args: torch.utils.data.DataLoader(ShortStream()),
    )

    with pytest.raises(RuntimeError, match="stopped after processing 0 of 3 selected samples"):
        launcher.main([])

    assert not (output / "inference_metrics_detailed.txt").exists()


def test_dataloader_ipc_rejects_an_overlong_socket_path(tmp_path, monkeypatch):
    from multiprocessing import util
    from scripts.entrypoints.eval import eval_trained_data as launcher

    if launcher.mp.get_sharing_strategy() != "file_descriptor":
        pytest.skip("file descriptor IPC is unavailable on this platform")
    long_temp = tmp_path / ("worker-temp-" * 12)
    long_temp.mkdir()
    monkeypatch.setattr(util, "get_temp_dir", lambda: str(long_temp))

    with pytest.raises(RuntimeError, match=r"UNIX socket: .*Use a short writable TMPDIR or --workers 0"):
        launcher._check_dataloader_ipc(1)
    launcher._check_dataloader_ipc(0)


def _stub_unlabelled_worker(launcher, monkeypatch, batch_sizes):
    runtime = SimpleNamespace(
        device="cpu", trajectory_representation="step_delta", data_collator=None, visual_memory_history_resolution={}
    )
    batches = [
        {"input_ids": torch.empty(size, 1, dtype=torch.long), "understander_images": torch.empty(size, 1)}
        for size in batch_sizes
    ]
    monkeypatch.setattr(launcher, "load_batch_worker_model", lambda *_args, **_kwargs: runtime)
    monkeypatch.setattr(launcher, "build_batch_worker_dataloader", lambda *_args, **_kwargs: (batches, None))
    monkeypatch.setattr(
        launcher, "prepare_batch_samples",
        lambda _batch, size, _loader_size: SimpleNamespace(gt_goal_strs=[None] * size, instructions=[""] * size),
    )
    monkeypatch.setattr(launcher, "build_batch_prompts", lambda *_args: (None, None, None))
    monkeypatch.setattr(launcher, "run_batch_inference", lambda *_args, **_kwargs: SimpleNamespace(predicted_goals=[]))
    monkeypatch.setattr(launcher, "denormalize_batch_outputs", lambda *_args, **_kwargs: {"gt_denorm_np": None})


@pytest.mark.parametrize(
    ("requested", "batch_sizes"),
    [(3, ()), (3, (2,)), (3, (2, 1)), (0, ())],
    ids=["no-batches", "missing-final-batch", "all-unlabelled", "empty-selection"],
)
def test_batch_launcher_requires_worker_to_consume_its_assignment(batch_output_case, monkeypatch, requested, batch_sizes):
    from scripts.entrypoints.eval import eval_trained_data as launcher

    launch, output = batch_output_case
    _stub_unlabelled_worker(launcher, monkeypatch, batch_sizes)

    def run_worker(worker, *, args, nprocs, join):
        assert nprocs == 1 and join
        worker(0, *args)

    partial_path = output / "partial_0.json"
    report_path = output / "inference_metrics_detailed.txt"
    processed = sum(batch_sizes)
    if processed < requested:
        with pytest.raises(RuntimeError, match=f"worker 0 stopped after processing {processed} of {requested}"):
            launch(run_worker, samples=requested)
        assert not partial_path.exists()
        assert not report_path.exists()
    else:
        launch(run_worker, samples=requested)
        partial = json.loads(partial_path.read_text(encoding="utf-8"))
        assert partial["completed_run_id"]
        assert partial["sample_logs"] == []
        assert "Total Samples Tested: 0" in report_path.read_text(encoding="utf-8")


def test_interrupted_progress_write_keeps_last_open_loop_shard(batch_case, monkeypatch):
    from scripts.entrypoints.eval import eval_trained_data as launcher

    _, output = batch_case
    output.mkdir()
    partial_path = output / "partial_0.json"
    _stub_unlabelled_worker(launcher, monkeypatch, (50, 50, 1))
    encode = json.JSONEncoder.iterencode
    previous = []

    def interrupt_second_progress(encoder, payload, _one_shot=False):
        if isinstance(payload, dict) and "metrics_stats" in payload and partial_path.exists():
            previous.append(partial_path.read_bytes())
            yield "{"
            raise OSError("fixture interrupted progress write")
        yield from encode(encoder, payload, _one_shot)

    monkeypatch.setattr(json.JSONEncoder, "iterencode", interrupt_second_progress)
    with pytest.raises(OSError, match="interrupted progress write"):
        launcher._batch_eval_worker(0, 1, list(range(101)), {
            "output_dir": str(output), "save_plots": False, "trajectory_representation": "step_delta",
            "run_id": "fixture", "seed": 73, "action_dim": 4, "num_inference_steps": 1,
        })

    assert len(previous) == 1
    assert partial_path.read_bytes() == previous[0]
    assert "completed_run_id" not in json.loads(previous[0])


def test_nonfinite_progress_does_not_replace_last_open_loop_shard(batch_case):
    from scripts.entrypoints.eval import eval_trained_data as launcher

    _, output = batch_case
    output.mkdir()
    partial_path = output / "partial_0.json"
    launcher._write_batch_shard(partial_path, {"metrics_stats": {"fde": [0.5]}})
    previous = partial_path.read_bytes()

    with pytest.raises(ValueError, match="Out of range float values"):
        launcher._write_batch_shard(partial_path, {"metrics_stats": {"fde": [float("nan")]}})

    assert partial_path.read_bytes() == previous
