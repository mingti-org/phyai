"""Fixed real-data GPU canary: train, fresh-process resume, and LIBERO evaluation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml


SEED = 20261020
STEPS = 4
SPLIT_STEP = 2
TOPOLOGY = "scripts/configs/runtime/accelerate/fsdp_full_shard_g2_limit_all_gathers.yaml"
BASELINE = Path("tools/ci/fixtures/pi05_e2e/baseline.json")
REPORT_SCHEMA = "enactive.pi05-e2e.v2"
RECIPES = {
    "smoke": {
        "steps": STEPS,
        "split_step": SPLIT_STEP,
        "batch_size": 1,
        "shuffle": False,
        "learning_rate": 1e-5,
        "warmup_steps": 0,
        "episode_offset": 0,
        "episodes": 2,
        "trials_per_task": 2,
    },
    "learning": {
        "steps": 8192,
        "split_step": 4096,
        "batch_size": 4,
        "shuffle": True,
        "learning_rate": 3e-5,
        "warmup_steps": 20,
        "episode_offset": 40,
        "episodes": 10,
        "trials_per_task": 50,
        "sample_indices": list(range(0, 85, 5)),
        "open_loop_horizon": 5,
    },
    "upstream": {
        "steps": 2000,
        "schedule_steps": 10000,
        "batch_size": 4,
        "global_batch_size": 256,
        "shuffle": True,
        "learning_rate": 2.5e-5,
        "warmup_steps": 500,
        "episode_offset": 40,
        "episodes": 10,
        "trials_per_task": 50,
        "sample_indices": list(range(0, 85, 5)),
        "open_loop_horizon": 5,
        "inference_steps": 5,
        "execute_horizon": 10,
    },
}


def source_digest() -> str:
    digest = hashlib.sha256()
    for root in ("cli", "enactive", "scripts", "tools"):
        for path in sorted(Path(root).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".yaml", ".yml"}:
                digest.update(str(path).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def checkpoint_digest(checkpoint: Path) -> str:
    """Bind the source weights and their input/normalization contract, not a path."""
    from enactive.core.checkpoint.loading import resolve_prompt_path

    files = sorted(
        path
        for path in checkpoint.rglob("*")
        if path.is_file()
        and path.suffix in {".json", ".safetensors", ".model", ".txt"}
        and not any(part.startswith("checkpoint-") for part in path.relative_to(checkpoint).parts[:-1])
    )
    if not any(path.suffix == ".safetensors" for path in files):
        raise ValueError("Initializer has no portable safetensors weights")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(checkpoint).as_posix().encode() + b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
    prompt, _ = resolve_prompt_path(
        checkpoint,
        env_var="ENACTIVE_SIM_PROMPT_PATH",
        repo_root=Path(__file__).resolve().parents[2],
        require_checkpoint=False,
    )
    digest.update(b"resolved_prompt\0" + Path(prompt).read_bytes())
    return digest.hexdigest()


def config_digests(root: Path) -> dict[str, str]:
    """Bind the exact training configuration carried by a reusable SFT result."""
    return {
        name: hashlib.sha256((root / f"{name}.yaml").read_bytes()).hexdigest() for name in ("model", "runtime", "data")
    }


def write_configs(root: Path, dataset: Path, *, recipe: str = "smoke") -> tuple[Path, Path, Path]:
    settings = RECIPES[recipe]
    model = yaml.safe_load(
        Path(
            "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state.yaml"
        ).read_text()
    )
    runtime = yaml.safe_load(Path("scripts/configs/runtime/vla__openpi_pi05_libero.yaml").read_text())
    runtime["runtime"].update(
        parameter_ema_decay=None,
        expected_global_batch_size=2 * settings["batch_size"],
        reduction_precision="fp32",
        export_precision="fp32",
    )
    runtime["training"].update(
        learning_rate=settings["learning_rate"],
        lr_scheduler_type="constant_with_warmup" if settings["warmup_steps"] else "constant",
        lr_scheduler_kwargs={},
        warmup_steps=settings["warmup_steps"],
    )
    if recipe in {"learning", "upstream"}:
        runtime["runtime"].update(
            prompt_path="scripts/configs/prompts/openpi_pi05_state_instruction.py", objectives={"action": 1.0}
        )
        runtime["training"]["dataloader_drop_last"] = True
    data = {
        "action_horizon": 10,
        "understander_image_resolution": 224,
        "shuffle": settings["shuffle"],
        "distributed_sampler_seed": SEED,
        "datasets": [
            {
                "adapter": "libero_joint_action",
                "path": str(dataset),
                "norm_stats_path": str(dataset / "meta/openpi_norm_stats.json"),
                "require_all_episodes": False,
                "episode_cache_size": 1,
            }
        ],
    }
    if recipe in {"learning", "upstream"}:
        from tools.ci.pi05_e2e_assets import LEARNING_SPLITS

        data["seed"] = SEED
        data["datasets"][0]["episode_cache_size"] = len(LEARNING_SPLITS["train"])
    if recipe == "upstream":
        from tools.ci.pi05_upstream_stage1 import configure_joint_stage1

        configure_joint_stage1(model, runtime, settings)
    paths = tuple(root / f"{name}.yaml" for name in ("model", "runtime", "data"))
    for path, payload in zip(paths, (model, runtime, data), strict=True):
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return paths


def verify_sample_order(
    root: Path,
    selection: dict,
    *,
    recipe: str = "smoke",
    source_files: dict | None = None,
    continuation: Path | None = None,
) -> dict:
    """Check the independent data manifest, not only two mutually matching runs."""
    settings = RECIPES[recipe]
    steps, batch_size = settings["steps"], settings["batch_size"]
    traces = [json.loads((root / f"training-trace-rank{rank}.json").read_text()) for rank in range(2)]
    if continuation is not None:
        for rank, trace in enumerate(traces):
            trace.extend(json.loads((continuation / f"training-trace-rank{rank}.json").read_text()))
    if any(len(trace) != steps or [row["step"] for row in trace] != list(range(1, steps + 1)) for trace in traces):
        raise AssertionError("Training trace differs from the fixed update budget")
    actual = [
        [
            [{key: sample[key] for key in ("episode_index", "frame_index")} for sample in trace[step]["samples"]]
            for trace in traces
        ]
        for step in range(steps)
    ]
    if any(len(samples) != batch_size for step in actual for samples in step):
        raise AssertionError("Training trace differs from the fixed per-rank batch size")
    eligible = selection.get("samples", [])
    if settings["shuffle"]:
        from torch.utils.data import DistributedSampler

        episodes = selection["episode_ids"]
        if not episodes or episodes != sorted(set(episodes)):
            raise AssertionError("Learning manifest must list ordered unique training episodes")
        lengths = {
            episode: [
                item["frames"]
                for name, item in (source_files or {}).items()
                if Path(name).name == f"episode_{episode:06d}.parquet"
            ]
            for episode in episodes
        }
        if any(len(values) != 1 or values[0] <= 0 for values in lengths.values()):
            raise AssertionError("Learning manifest lacks complete training frame counts")
        eligible = [
            {"episode_index": episode, "frame_index": frame}
            for episode in episodes
            for frame in range(lengths[episode][0])
        ]
        if len(eligible) != selection["frames"]:
            raise AssertionError("Learning manifest total frame count differs")
        expected, epoch = [], 0
        while len(expected) < steps:
            by_rank = []
            for rank in range(2):
                sampler = DistributedSampler(
                    eligible, num_replicas=2, rank=rank, shuffle=True, seed=SEED, drop_last=True
                )
                sampler.set_epoch(epoch)
                by_rank.append(list(sampler))
            batches = len(by_rank[0]) // batch_size
            if not batches:
                raise AssertionError("Learning manifest cannot provide one full distributed batch")
            expected.extend(
                [
                    [[eligible[index] for index in indices[start : start + batch_size]] for indices in by_rank]
                    for start in range(0, batches * batch_size, batch_size)
                ]
            )
            epoch += 1
        expected = expected[:steps]
    else:
        expected = [[[eligible[step * 2 + rank]] for rank in range(2)] for step in range(steps)]
    if actual != expected:
        raise AssertionError("Actual training sample order differs from the fixed manifest and seeded sampler")
    seen = {(item["episode_index"], item["frame_index"]) for step in actual for rank in step for item in rank}
    if settings["shuffle"] and len(seen) != len(eligible):
        raise AssertionError("Learning budget did not cover every eligible training frame")
    return {
        "sha256": hashlib.sha256(json.dumps(actual, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "updates": steps,
        "world_size": 2,
        "per_rank_batch_size": batch_size,
        "samples_consumed": steps * 2 * batch_size,
        "unique_frames": len(seen),
        "eligible_frames": len(eligible),
        "episode_ids": sorted({episode for episode, _ in seen}),
    }


def numerical_signature(report: dict, output: Path, evaluation: dict) -> dict:
    traces = [json.loads((output / f"full/training-trace-rank{rank}.json").read_text()) for rank in range(2)]
    signature = {
        "initializer_sha256": report["initializer_sha256"],
        "seed": report["seed"],
        "environment": report["environment"],
        "dataset_files": {key: item["sha256"] for key, item in report["assets"]["files"].items()},
        "gpu": json.loads((output / "full/training-start-rank0.json").read_text())["gpu"],
        "loss": [row["loss"] for rows in traces for row in rows],
        "grad_norm": [row["grad_norm"] for rows in traces for row in rows],
        "open_loop": {
            name: evaluation["open_loop"]["metrics"][name]
            for name in ("mae", "rmse", "normalized_mae", "normalized_rmse")
        },
        "closed_loop": {item["episode_id"]: bool(item["success"]) for item in evaluation["closed_loop"]["episodes"]},
    }
    if "learning" in report:
        signature["learning"] = {
            name: report["learning"][name] for name in ("initial_loss", "trained_loss", "zero_lr_loss")
        }
    if report.get("recipe") == "learning":
        signature.update(
            recipe="learning",
            recipe_settings=RECIPES["learning"],
            sample_order=report["sample_order"],
            normalization_sha256=report["assets"]["normalization"]["sha256"],
            physical_action_learning=report["learning"]["physical_actions"],
            task_learning=report["task_learning"],
        )
    return signature


def check_learning(probe: dict) -> dict:
    """A fixed-input improvement must disappear when optimizer updates are disabled."""
    initial, trained, control = probe["checkpoints"]
    for candidate in (trained, control):
        if [row["batch_sha256"] for row in candidate["batches"]] != [row["batch_sha256"] for row in initial["batches"]]:
            raise AssertionError("Learning probe inputs differ between checkpoints")
    before, after, zero = (item["mean_loss"] for item in (initial, trained, control))
    if not all(math.isfinite(value) for value in (before, after, zero)) or before <= 0:
        raise AssertionError("Learning probe requires finite losses and a positive initial loss")
    if any(left["loss"] != right["loss"] for left, right in zip(initial["batches"], control["batches"], strict=True)):
        raise AssertionError("Zero-learning-rate control changed fixed-input loss")
    if zero != before:
        raise AssertionError("Zero-learning-rate control changed mean loss")
    improvement = (before - after) / before
    if improvement < 0.01:
        raise AssertionError(f"Training must reduce fixed-input loss by at least 1%; got {improvement:.6%}")
    valid_before, valid_after, valid_zero = (item["mean_valid_action_loss"] for item in (initial, trained, control))
    if not all(math.isfinite(value) for value in (valid_before, valid_after, valid_zero)) or valid_before <= 0:
        raise AssertionError("Learning requires finite physical-action losses and a positive initial loss")
    if valid_zero != valid_before or any(
        left["valid_action_loss"] != right["valid_action_loss"]
        for left, right in zip(initial["batches"], control["batches"], strict=True)
    ):
        raise AssertionError("Zero-learning-rate control changed physical-action loss")
    valid_improvement = (valid_before - valid_after) / valid_before
    if valid_improvement < 0.01:
        raise AssertionError("Fitting padded action dimensions does not establish physical-action learning")
    return {
        "passed": True,
        "initial_loss": before,
        "trained_loss": after,
        "zero_lr_loss": zero,
        "relative_loss_decrease": improvement,
        "minimum_relative_decrease": 0.01,
        "physical_actions": {
            "initial_loss": valid_before,
            "trained_loss": valid_after,
            "zero_lr_loss": valid_zero,
            "relative_loss_decrease": valid_improvement,
        },
    }


def check_task_learning(initial: dict, trained: dict, assets: dict, *, recipe: str = "learning") -> dict:
    """Require heldout action improvement and additional native task successes."""
    import numpy as np
    from tools.ci.pi05_e2e_evaluation import action_metrics, compare_evaluations

    paired = compare_evaluations(initial, trained, max_relative_regression=0.0)
    settings = RECIPES[recipe]
    expected_episodes = [
        f"libero_spatial:task-00:trial-{trial:02d}"
        for trial in range(settings["episode_offset"], settings["episode_offset"] + settings["episodes"])
    ]
    external = assets["splits"]["external_holdout"]["episode_ids"]
    if len(external) != 1:
        raise ValueError("Learning evaluation requires the fixed external holdout episode")
    expected_samples = [f"episode-{external[0]:06d}:frame-{frame:06d}" for frame in settings["sample_indices"]]
    if assets["splits"]["external_holdout"]["frames"] != len(expected_samples) * settings["open_loop_horizon"]:
        raise ValueError("Learning open-loop selections must cover the complete fixed external episode")
    expected_files = {
        name: item["sha256"]
        for name, item in assets["files"].items()
        if Path(name).name == f"episode_{external[0]:06d}.parquet"
    }
    if len(expected_files) != 1:
        raise ValueError("Learning manifest lacks the external holdout source checksum")
    metrics = {}
    scale = np.asarray(initial["open_loop"]["quantile_ranges"], dtype=np.float64)
    for name, evaluation in (("initial", initial), ("trained", trained)):
        data = evaluation["open_loop"]
        fixed_settings = {
            "seed": SEED,
            "inference_steps": settings.get("inference_steps", 10),
            "execute_horizon": settings.get("execute_horizon", 5),
            "max_steps": 220,
            "suite": "libero_spatial",
            **{
                key: settings[key]
                for key in ("episode_offset", "episodes", "trials_per_task", "sample_indices", "open_loop_horizon")
            },
        }
        if any(evaluation["settings"].get(key) != value for key, value in fixed_settings.items()):
            raise ValueError("Learning evaluation differs from the fixed final protocol")
        if (
            data["sample_ids"] != expected_samples
            or [sample["sample_id"] for sample in data["samples"]] != expected_samples
            or data["source_files_sha256"] != expected_files
            or not np.array_equal(data["quantile_ranges"], scale)
        ):
            raise ValueError("Learning evaluation samples, source files or normalization differ")
        predictions, targets = [], []
        for sample in data["samples"]:
            action_metrics(sample["prediction"], sample["target"], scale)
            if np.asarray(sample["target"]).shape != (settings["open_loop_horizon"], 7):
                raise ValueError("Learning open-loop samples must contain five complete physical actions")
            predictions.append(np.asarray(sample["prediction"], dtype=np.float64))
            targets.append(np.asarray(sample["target"], dtype=np.float64))
        target = np.concatenate(targets)
        metrics[name] = action_metrics(np.concatenate(predictions), target, scale)
        episodes = evaluation["closed_loop"]["episodes"]
        if [item["episode_id"] for item in episodes] != expected_episodes or any(
            type(item["success"]) is not bool for item in episodes
        ):
            raise ValueError("Learning evaluation must contain the fixed final native trials and boolean successes")
    metrics["zero_command"] = action_metrics(np.zeros_like(target), target, scale)
    improvements = {
        baseline: {
            key: metrics[baseline][key] - metrics["trained"][key] for key in ("normalized_mae", "normalized_rmse")
        }
        for baseline in ("initial", "zero_command")
    }
    native = paired["checks"]["closed_loop_successes"]
    checks = {
        "state_response": trained["open_loop"].get("state_response", {}).get("passed") is True,
        "physical_open_loop_improvement": all(
            value > 1e-6 for values in improvements.values() for value in values.values()
        ),
        "seeded_open_loop_repeat": paired["checks"]["seeded_open_loop_repeat"]["passed"],
        "no_lost_initial_successes": native["passed"],
        "additional_native_success": native["candidate"] > native["baseline"],
    }
    return {
        "proven": all(checks.values()),
        "checks": checks,
        "metrics": metrics,
        "open_loop_improvements": improvements,
        "native_successes": native,
        "episode_ids": expected_episodes,
        "scope": "Fixed single-task heldout trials; demonstration/SDK initial-state disjointness is unproven, not a full LIBERO benchmark",
    }


def check_control_training(
    output: Path,
    initializer: Path,
    *,
    steps: int = STEPS,
    prepared_norm_stats: dict | None = None,
) -> dict:
    from tools.ci.pi05_e2e_training import _compare_weights

    for rank in range(2):
        starts = [
            json.loads((output / name / f"training-start-rank{rank}.json").read_text())
            for name in ("full", "prefix", "zero-lr")
        ]
        if any(start["global_step"] != 0 or start["witnesses"] != starts[0]["witnesses"] for start in starts):
            raise AssertionError("Training and zero-LR control did not start from identical random weights")
        full, control = [
            json.loads((output / name / f"training-trace-rank{rank}.json").read_text()) for name in ("full", "zero-lr")
        ]
        if (
            len(full) != steps
            or len(control) != steps
            or any(
                any(left[key] != right[key] for key in ("step", "batch_sha256", "samples"))
                for left, right in zip(full, control, strict=True)
            )
        ):
            raise AssertionError("Zero-LR control changed training inputs, sample order or update budget")
    return _compare_weights(
        initializer, output / "zero-lr", atol=0.0, rtol=0.0, prepared_norm_stats=prepared_norm_stats
    )


def check_baseline(actual: dict, baseline: dict) -> dict:
    """Independent measured reference prevents both paired runs regressing together."""
    expected = baseline["measurements"]
    for name in ("initializer_sha256", "seed", "environment", "dataset_files", "gpu"):
        if actual[name] != expected[name]:
            raise AssertionError(f"Measured baseline identity differs: {name}")
    for name in ("recipe", "recipe_settings", "sample_order", "normalization_sha256"):
        if actual.get(name) != expected.get(name):
            raise AssertionError(f"Measured baseline recipe contract differs: {name}")
    for name in ("loss", "grad_norm"):
        tolerance = baseline["tolerances"][name]
        if len(actual[name]) != len(expected[name]) or not all(
            math.isfinite(value) and math.isclose(value, target, **tolerance)
            for value, target in zip(actual[name], expected[name], strict=True)
        ):
            raise AssertionError(f"Real training {name} changed beyond the reviewed baseline tolerance")
    tolerance = baseline["tolerances"]["open_loop"]
    for name, target in expected["open_loop"].items():
        if not math.isfinite(actual["open_loop"][name]) or not math.isclose(
            actual["open_loop"][name], target, **tolerance
        ):
            raise AssertionError(f"Open-loop {name} changed beyond the reviewed baseline tolerance")
    if actual["closed_loop"] != expected["closed_loop"]:
        raise AssertionError("Fixed LIBERO episode outcomes changed from the measured baseline")
    if "learning" in expected or "learning" in actual:
        for name in ("initial_loss", "trained_loss", "zero_lr_loss"):
            if not math.isclose(actual["learning"][name], expected["learning"][name], **baseline["tolerances"]["loss"]):
                raise AssertionError(f"Fixed-input learning {name} changed beyond the measured baseline tolerance")
    if "physical_action_learning" in actual or "physical_action_learning" in expected:
        for name in ("initial_loss", "trained_loss", "zero_lr_loss"):
            if not math.isclose(
                actual["physical_action_learning"][name],
                expected["physical_action_learning"][name],
                **baseline["tolerances"]["loss"],
            ):
                raise AssertionError(f"Physical-action learning {name} differs from the measured baseline")
    if "task_learning" in actual or "task_learning" in expected:
        if actual["task_learning"]["native_successes"] != expected["task_learning"]["native_successes"]:
            raise AssertionError("Task-learning initial/trained outcomes differ from the measured baseline")
    return {"passed": True, "tolerances": baseline["tolerances"]}


def run(args: argparse.Namespace) -> None:
    if getattr(args, "recipe", "smoke") == "upstream":
        from tools.ci.pi05_upstream_stage1 import run_upstream

        return run_upstream(args)
    from tools.ci.pi05_e2e_assets import prepare_assets, prepare_learning_assets, verify_libero_environment
    from tools.ci.pi05_e2e_evaluation import compare_evaluations

    recipe = getattr(args, "recipe", "smoke")
    settings = RECIPES[recipe]
    steps, split_step = settings["steps"], settings["split_step"]
    if recipe == "learning" and args.initialization != "random":
        raise ValueError("The learning recipe requires --initialization random")
    baseline_path = (
        BASELINE.with_name("learning-baseline.json")
        if recipe == "learning"
        else BASELINE
        if args.initialization == "pretrained"
        else BASELINE.with_name("random-baseline.json")
    )
    if recipe == "learning" and not args.record_baseline and not baseline_path.is_file():
        raise FileNotFoundError(
            f"Learning needs a reviewed measured baseline: {baseline_path}; use --record-baseline only for explicit calibration"
        )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": REPORT_SCHEMA,
        "passed": False,
        "seed": SEED,
        "initialization": args.initialization,
        "recipe": recipe,
        "recipe_settings": settings,
        "steps": steps,
        "split_step": split_step,
        "stages": [],
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": source_digest(),
        "environment": {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "accelerate", "safetensors")
        },
        "scope": (
            "Two-GPU random training/resume and fixed heldout task-learning acceptance; not a full LIBERO benchmark"
            if recipe == "learning"
            else "Two-GPU training/resume and a fixed LIBERO smoke; not a full benchmark or learning-quality claim"
        ),
    }
    env = {
        **os.environ,
        "PYTHONHASHSEED": str(SEED),
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "CUDA_FORCE_PRELOAD_LIBRARIES": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "NO_ALBUMENTATIONS_UPDATE": "1",
        "MUJOCO_GL": "osmesa",
        "PYOPENGL_PLATFORM": "osmesa",
    }

    def stage(name: str, command: list[str]) -> None:
        print(f"[{name}] {' '.join(command)}", flush=True)
        record = {"name": name, "command": command, "started": time.time()}
        report["stages"].append(record)
        with (output / f"{name}.log").open("w") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        record.update(returncode=result.returncode, seconds=time.time() - record["started"])
        if result.returncode:
            print((output / f"{name}.log").read_text()[-12000:], file=sys.stderr)
            raise subprocess.CalledProcessError(result.returncode, command)

    try:
        report["simulator_environment"] = verify_libero_environment(args.libero_root, args.libero_python)
        actual = checkpoint_digest(args.checkpoint)
        if actual != args.checkpoint_sha256:
            raise ValueError(f"Initializer digest mismatch: expected {args.checkpoint_sha256}, got {actual}")
        report["reference_checkpoint_sha256"] = actual
        initializer = args.checkpoint
        if args.initialization == "random":
            initializer = output / "random-initializer"
            stage(
                "random-initialization",
                [
                    sys.executable,
                    "-m",
                    "tools.ci.pi05_e2e_initialization",
                    "--reference",
                    str(args.checkpoint),
                    "--output",
                    str(initializer),
                    "--seed",
                    str(SEED),
                ],
            )
            actual = checkpoint_digest(initializer)
            report["random_initialization"] = json.loads((initializer / "initialization.json").read_text())
        report["initializer_sha256"] = actual
        stage("validate-initializer", [sys.executable, "-m", "cli", "ckpt", "validate", str(initializer)])
        assets = (
            prepare_learning_assets(args.assets or output / "assets", libero_root=args.libero_root)
            if recipe == "learning"
            else prepare_assets(args.assets or output / "assets")
        )
        report["assets"] = assets
        model, runtime, data = write_configs(
            output, Path(assets["splits"]["train"]["root"]), recipe=recipe
        )
        report["config_sha256"] = config_digests(output)
        train = [
            sys.executable,
            "-m",
            "accelerate.commands.launch",
            "--config_file",
            TOPOLOGY,
            "--main_process_port",
            "0",
            "--module",
            "tools.ci.pi05_e2e_training",
            "run",
            "--model-config",
            str(model),
            "--runtime-config",
            str(runtime),
            "--data-config",
            str(data),
            "--steps",
            str(steps),
            "--save-step",
            str(split_step),
            "--seed",
            str(SEED),
            "--batch-size",
            str(settings["batch_size"]),
            "--accelerate-config",
            TOPOLOGY,
        ]
        full, prefix, resumed = (output / name for name in ("full", "prefix", "resumed"))
        fresh = [*train, "--init", str(initializer)]
        stage("train-full", fresh + ["--output", str(full)])
        stage("train-prefix", fresh + ["--output", str(prefix), "--stop-after-step", str(split_step)])
        stage(
            "train-resume",
            train + ["--output", str(resumed), "--resume-from-checkpoint", str(prefix / f"checkpoint-{split_step}")],
        )
        stage(
            "compare-training",
            [
                sys.executable,
                "-m",
                "tools.ci.pi05_e2e_training",
                "compare",
                "--reference",
                str(full),
                "--interrupted",
                str(prefix),
                "--resumed",
                str(resumed),
                "--steps",
                str(steps),
                "--split-step",
                str(split_step),
                "--output",
                str(output / "training.json"),
            ],
        )
        order_args = {"recipe": recipe, "source_files": assets["files"]}
        report["sample_order"] = verify_sample_order(full, assets["splits"]["train"], **order_args)
        restored_order = verify_sample_order(prefix, assets["splits"]["train"], continuation=resumed, **order_args)
        if restored_order != report["sample_order"]:
            raise AssertionError("Fresh-process resume changed the fixed sample-order hash")
        if args.initialization == "random":
            stage("train-zero-lr", fresh + ["--output", str(output / "zero-lr"), "--zero-learning-rate-control"])
            prepared_stats = None
            if recipe == "learning":
                source_stats = json.loads(Path(assets["normalization"]["path"]).read_text())["norm_stats"]
                prepared_stats = {"state": source_stats["state"], "action": source_stats["actions"]}
            control_weights = check_control_training(
                output, initializer, steps=steps, prepared_norm_stats=prepared_stats
            )
            stage(
                "probe-learning",
                [
                    sys.executable,
                    "-m",
                    "tools.ci.pi05_e2e_training",
                    "probe",
                    "--model-config",
                    str(model),
                    "--runtime-config",
                    str(runtime),
                    "--data-config",
                    str(data),
                    "--output",
                    str(output / "loss-probe"),
                    "--seed",
                    str(SEED),
                    "--steps",
                    str(steps),
                    "--save-step",
                    str(split_step),
                    "--batch-size",
                    str(settings["batch_size"]),
                    "--checkpoints",
                    str(initializer),
                    str(full),
                    str(output / "zero-lr"),
                    "--batches",
                    str(full / "probe-batch-rank0.pt"),
                    str(full / "probe-batch-rank1.pt"),
                ],
            )
            report["learning"] = check_learning(json.loads((output / "loss-probe/loss-probe.json").read_text()))
            report["learning"]["zero_lr_weights"] = control_weights
        candidates = [("full", full), ("resumed", resumed)]
        report["trained_checkpoint_sha256"] = checkpoint_digest(full)
        if args.initialization == "random":
            # The control export owns the selected prompt and train-only stats;
            # its trainable parameters remain exactly the random initializer's.
            candidates.insert(0, ("initial", output / "zero-lr" if recipe == "learning" else initializer))
        heldout = assets["splits"]["external_holdout" if recipe == "learning" else "heldout"]
        for name, checkpoint in candidates:
            stage(f"validate-{name}", [sys.executable, "-m", "cli", "ckpt", "validate", str(checkpoint)])
            stage(
                f"evaluate-{name}",
                [
                    sys.executable,
                    "-m",
                    "tools.ci.pi05_e2e_evaluation",
                    "--checkpoint",
                    str(checkpoint),
                    "--dataset",
                    heldout["root"],
                    "--sample-indices",
                    *map(str, settings.get("sample_indices", [0, 10, 20])),
                    "--libero-root",
                    str(args.libero_root),
                    "--libero-python",
                    str(args.libero_python),
                    "--output",
                    str(output / f"eval-{name}"),
                    "--seed",
                    str(SEED),
                    "--episodes",
                    str(settings["episodes"]),
                    "--trials-per-task",
                    str(settings["trials_per_task"]),
                    "--episode-offset",
                    str(settings["episode_offset"]),
                    "--suite",
                    "libero_spatial",
                    "--max-steps",
                    "220",
                    "--inference-steps",
                    "10",
                    "--execute-horizon",
                    "5",
                ]
                + (["--open-loop-horizon", str(settings["open_loop_horizon"])] if recipe == "learning" else [])
                + (["--require-state-response"] if recipe == "learning" and name != "initial" else []),
            )
        report["training"] = json.loads((output / "training.json").read_text())
        evaluations = [
            json.loads((output / f"eval-{name}/evaluation.json").read_text()) for name in ("full", "resumed")
        ]
        report["evaluation"] = compare_evaluations(*evaluations, max_relative_regression=0.0)
        if args.initialization == "random":
            before = json.loads((output / "eval-initial/evaluation.json").read_text())
            report["before_after_evaluation"] = {
                name: {
                    "open_loop": evaluation["open_loop"]["metrics"],
                    "closed_loop": [
                        {key: episode[key] for key in ("episode_id", "success", "termination_info")}
                        for episode in evaluation["closed_loop"]["episodes"]
                    ],
                }
                for name, evaluation in (("initial", before), ("trained", evaluations[0]))
            }
            if recipe == "learning":
                report["task_learning"] = check_task_learning(before, evaluations[0], assets)
                if not report["task_learning"]["proven"]:
                    raise AssertionError(
                        "Learning recipe requires strict heldout action gains and additional native LIBERO success"
                    )
        if not report["evaluation"]["passed"]:
            raise AssertionError("Fresh-process restored policy changed fixed open/closed-loop behavior")
        if checkpoint_digest(full) != report["trained_checkpoint_sha256"]:
            raise AssertionError("The trained checkpoint changed during SFT evaluation")
        signature = numerical_signature(report, output, evaluations[0])
        report["measurements"] = signature
        if args.record_baseline:
            baseline = {
                "schema": "enactive.pi05-e2e-baseline.v1",
                "measurements": signature,
                "source_sha256": report["source_sha256"],
                "tolerances": {
                    "loss": {"abs_tol": 1e-5, "rel_tol": 1e-4},
                    "grad_norm": {"abs_tol": 1e-5, "rel_tol": 1e-4},
                    "open_loop": {"abs_tol": 1e-4, "rel_tol": 1e-3},
                },
            }
            args.record_baseline.parent.mkdir(parents=True, exist_ok=True)
            args.record_baseline.write_text(json.dumps(baseline, indent=2, allow_nan=False) + "\n")
            report["baseline"] = {"recorded": str(args.record_baseline), "verified": False}
        else:
            report["baseline"] = check_baseline(signature, json.loads(baseline_path.read_text()))
        report["passed"] = True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "libero-root", "libero-python", "output"):
        parser.add_argument("--" + name, type=lambda value: Path(value).expanduser().absolute(), required=True)
    parser.add_argument(
        "--checkpoint-sha256",
        required=True,
        help="Reviewed initializer digest from checkpoint_digest(), including all weights and sidecars",
    )
    parser.add_argument(
        "--initialization",
        choices=("pretrained", "random"),
        default="pretrained",
        help="Use reviewed weights, or construct all parameters from config and seed with a zero-LR learning control",
    )
    parser.add_argument(
        "--recipe",
        choices=tuple(RECIPES),
        default="smoke",
        help="smoke: four updates; learning: legacy random learning gate; upstream: pretrained joint Stage1 adapted to LIBERO",
    )
    parser.add_argument(
        "--pretrained-provenance",
        type=Path,
        help="Required for upstream: reviewed pi05_base source/conversion identity receipt",
    )
    parser.add_argument(
        "--pretrained-provenance-sha256",
        help="Reviewed SHA256 of the provenance receipt; a source-family label alone is insufficient",
    )
    parser.add_argument(
        "--assets", type=Path, help="Optional verified download cache; defaults to fresh temporary downloads"
    )
    parser.add_argument(
        "--record-baseline",
        type=Path,
        help="Explicit calibration only; CI always checks the committed measured baseline",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
