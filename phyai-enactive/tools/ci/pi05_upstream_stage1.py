"""Pretrained joint RLinf Stage1 recipe, adapted to the existing LIBERO trainer.

This is not a literal reproduction of the separate native ManiSkill experiment.
The reviewed provenance digest is the source-authenticity trust root; all bound
local bytes are independently checked. Successful execution is not task learning.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

from tools.ci.pi05_pretrained_provenance import file_sha256, verify_pretrained_provenance


def configure_joint_stage1(model: dict, runtime: dict, settings: dict) -> None:
    preset = yaml.safe_load(
        Path(
            "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_rlt_mot_attention_qk_softmax_fp32.yaml"
        ).read_text()
    )
    model["model"]["rlt"] = preset["model"]["rlt"]
    runtime["runtime"].update(
        expected_global_batch_size=settings["global_batch_size"],
        parameter_ema_decay=None,
        tune_vlm=True,
        tune_dit=True,
        tune_understander_lora=False,
        freeze_vlm_visual_encoder=False,
        understander_action_grad_last_n_layers=-1,
        enable_knowledge_insulation=False,
        objectives={"action": 1.0, "representation": 1.0, "language": 0.0},
    )
    runtime["training"].update(
        max_steps=settings["schedule_steps"],
        learning_rate=settings["learning_rate"],
        warmup_steps=settings["warmup_steps"],
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": 0.1, "num_cycles": 0.5},
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        weight_decay=1e-10,
        max_grad_norm=1.0,
        per_device_train_batch_size=settings["batch_size"],
        gradient_accumulation_steps=settings["global_batch_size"] // (2 * settings["batch_size"]),
    )


def verify_joint_training(root: Path, selection: dict, source_files: dict, settings: dict, *, seed: int) -> dict:
    """Rebuild shuffled rank batches, including native partial epoch-end windows."""
    from torch.utils.data import DistributedSampler
    from tools.ci.pi05_e2e_training import JOINT_COMPONENTS

    steps, micro = settings["steps"], settings["batch_size"]
    accumulation = settings["global_batch_size"] // (2 * micro)
    eligible = []
    for episode in selection["episode_ids"]:
        matches = [
            value["frames"]
            for name, value in source_files.items()
            if Path(name).name == f"episode_{episode:06d}.parquet"
        ]
        if len(matches) != 1 or matches[0] <= 0:
            raise AssertionError("Training frame manifest is incomplete")
        eligible.extend({"episode_index": episode, "frame_index": frame} for frame in range(matches[0]))
    if len(eligible) != selection["frames"]:
        raise AssertionError("Training frame manifest total differs")
    expected, epoch = [], 0
    while len(expected) < steps:
        ranks = []
        for rank in range(2):
            sampler = DistributedSampler(eligible, num_replicas=2, rank=rank, shuffle=True, seed=seed, drop_last=True)
            sampler.set_epoch(epoch)
            indices = list(sampler)
            ranks.append(
                [
                    [eligible[i] for i in indices[start : start + micro]]
                    for start in range(0, len(indices) - micro + 1, micro)
                ]
            )
        if not ranks[0]:
            raise AssertionError("Training data cannot form a full microbatch")
        expected.extend(
            [[rows[start : start + accumulation] for rows in ranks] for start in range(0, len(ranks[0]), accumulation)]
        )
        epoch += 1
    expected = expected[:steps]
    counts = []
    trace_digests = {}
    for rank in range(2):
        trace_path = root / f"training-trace-rank{rank}.json"
        rows = json.loads(trace_path.read_text())
        if len(rows) != steps or [row["step"] for row in rows] != list(range(1, steps + 1)):
            raise AssertionError("Joint Stage1 update budget differs")
        actual = []
        for row in rows:
            if not math.isfinite(row["grad_norm"]) or row["grad_norm"] <= 0:
                raise AssertionError("Invalid actual gradient norm")
            batches = row["microbatches"]
            for batch in batches:
                if not math.isfinite(batch["loss"]) or not all(
                    math.isfinite(batch["objectives"][key]) and batch["objectives"][key] >= 0
                    for key in ("action_loss", "loss_representation")
                ):
                    raise AssertionError("Missing or nonfinite joint objectives")
            actual.append(
                [
                    [{key: item[key] for key in ("episode_index", "frame_index")} for item in batch["samples"]]
                    for batch in batches
                ]
            )
        if actual != [update[rank] for update in expected]:
            raise AssertionError("Actual accumulated data order differs from the seeded manifest")
        end = json.loads((root / f"training-end-rank{rank}.json").read_text())
        if end["global_step"] != steps or not all(
            end["joint_component_changed_witnesses_global"].get(key, 0) > 0 for key in JOINT_COMPONENTS
        ):
            raise AssertionError("Joint Stage1 has no observed updates in an intended component")
        trace_digests[str(rank)] = file_sha256(trace_path)
        counts.append([sum(map(len, update)) for update in actual])
    batch_sizes = [left + right for left, right in zip(*counts, strict=True)]
    contract = json.loads((root / "training-contract.json").read_text())
    if (
        contract["world_size"] != 2
        or contract["training"]["gradient_accumulation_steps"] != accumulation
        or contract["runtime"]["expected_global_batch_size"] != settings["global_batch_size"]
        or contract["training"]["max_steps"] != settings["schedule_steps"]
    ):
        raise AssertionError("Resolved shared Trainer batch or schedule contract differs")
    return {
        "passed": True,
        "updates": steps,
        "target_global_batch_size": settings["global_batch_size"],
        "actual_global_batch_sizes": batch_sizes,
        "partial_epoch_end_updates": sum(count != settings["global_batch_size"] for count in batch_sizes),
        "samples_consumed": sum(batch_sizes),
        "trace_sha256": trace_digests,
        "joint_updates": "Sampled parameter witnesses changed in all five intended components; not a full tensor delta audit",
        "resume_parity": "Not measured by the long upstream recipe; use the separate short smoke",
    }


def verify_initial_control(output: Path, initializer: Path, assets: dict) -> dict:
    """P0 exports task stats and seeded RLT layers, with no learned VLA change."""
    from tools.ci.pi05_e2e_training import _compare_weights

    for rank in range(2):
        starts = [
            json.loads((output / name / f"training-start-rank{rank}.json").read_text()) for name in ("full", "initial")
        ]
        if any(start["global_step"] != 0 or start["witnesses"] != starts[0]["witnesses"] for start in starts):
            raise AssertionError("Full training and P0 did not start with the same seeded joint model")
        traces = [
            json.loads((output / name / f"training-trace-rank{rank}.json").read_text()) for name in ("full", "initial")
        ]
        if len(traces[1]) != 1 or traces[0][0] != traces[1][0]:
            raise AssertionError("P0 must execute exactly the same first accumulated update")
        end = json.loads((output / "initial" / f"training-end-rank{rank}.json").read_text())
        if (
            end["global_step"] != 1
            or end["zero_learning_rate_control"] is not True
            or end["changed_tensors"] != 0
            or end["witnesses"] != starts[0]["witnesses"]
        ):
            raise AssertionError("P0 changed trainable parameters or did not complete exactly one update")
    stats = json.loads(Path(assets["normalization"]["path"]).read_text())["norm_stats"]
    weights = _compare_weights(
        initializer,
        output / "initial",
        atol=0.0,
        rtol=0.0,
        prepared_norm_stats={"state": stats["state"], "action": stats["actions"]},
        added_prefixes=("rlt_module.",),
    )
    if not weights.get("additional_finite_tensors"):
        raise AssertionError("P0 did not initialize the required RLT module")
    return {
        "passed": True,
        "optimizer_updates": 1,
        "learning_rate": 0.0,
        "pretrained_vla_weights": weights,
        "scope": "All common VLA tensors exact except checked task normalization; seeded RLT trainable witnesses unchanged",
    }


def run_upstream(args) -> None:
    from tools.ci.pi05_e2e import (
        RECIPES,
        REPORT_SCHEMA,
        SEED,
        TOPOLOGY,
        checkpoint_digest,
        check_task_learning,
        config_digests,
        source_digest,
        write_configs,
    )
    from tools.ci.pi05_e2e_assets import prepare_learning_assets, verify_libero_environment

    if args.initialization != "pretrained":
        raise ValueError("The upstream recipe requires --initialization pretrained")
    if args.record_baseline:
        raise ValueError("The upstream recipe records measurements, not a golden numerical baseline")
    settings = RECIPES["upstream"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": REPORT_SCHEMA,
        "passed": False,
        "recipe": "upstream",
        "recipe_settings": settings,
        "initialization": "pretrained",
        "stage1_mode": "pretrained_joint",
        "task_adaptation": "libero",
        "seed": SEED,
        "steps": settings["steps"],
        "stages": [],
        "source_sha256": source_digest(),
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "environment": {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "accelerate", "safetensors")
        },
        "scope": "Pretrained joint Stage1 through Enactive; LIBERO adaptation, not native ManiSkill reproduction",
        "upstream_differences": [
            "LIBERO 38 demonstrations, state8/action7, instead of ManiSkill 400/state9/action8",
            "Two-GPU FP32 master/optimizer and BF16 compute; existing Enactive visual and attention implementations",
            "Target global256 via accumulation; shared Trainer may use smaller epoch-end updates",
            "HF linear warmup/cosine scheduler with horizon10000; not bitwise native scheduler parity",
        ],
        "task_learning": {
            "proven": False,
            "measured": False,
            "reason": "P0 and trained paired evaluation has not completed",
        },
        "baseline": {"verified": False, "reason": "No reviewed measured upstream golden baseline"},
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

    def stage(name, command):
        record = {"name": name, "command": command, "started": time.time()}
        report["stages"].append(record)
        print(f"[{name}] {' '.join(command)}", flush=True)
        with (output / f"{name}.log").open("w") as handle:
            result = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
        record.update(returncode=result.returncode, seconds=time.time() - record["started"])
        if result.returncode:
            raise subprocess.CalledProcessError(result.returncode, command)

    try:
        actual = checkpoint_digest(args.checkpoint)
        if actual != args.checkpoint_sha256:
            raise ValueError("Initializer checkpoint digest differs from reviewed identity")
        report["pretrained_provenance"] = verify_pretrained_provenance(
            args.checkpoint, args.pretrained_provenance, args.pretrained_provenance_sha256, actual
        )
        report.update(initializer_sha256=actual, reference_checkpoint_sha256=actual)
        report["simulator_environment"] = verify_libero_environment(args.libero_root, args.libero_python)
        stage("validate-initializer", [sys.executable, "-m", "cli", "ckpt", "validate", str(args.checkpoint)])
        assets = prepare_learning_assets(args.assets or output / "assets", libero_root=args.libero_root)
        report["assets"] = assets
        model, runtime, data = write_configs(
            output, Path(assets["splits"]["train"]["root"]), recipe="upstream"
        )
        report["config_sha256"] = config_digests(output)
        full = output / "full"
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
            "--init",
            str(args.checkpoint),
            "--model-config",
            str(model),
            "--runtime-config",
            str(runtime),
            "--data-config",
            str(data),
            "--steps",
            str(settings["schedule_steps"]),
            "--seed",
            str(SEED),
            "--batch-size",
            str(settings["batch_size"]),
            "--global-batch-size",
            str(settings["global_batch_size"]),
            "--joint-stage1",
            "--accelerate-config",
            TOPOLOGY,
        ]
        stage(
            "train-full",
            train
            + [
                "--stop-after-step",
                str(settings["steps"]),
                "--save-step",
                str(settings["steps"]),
                "--output",
                str(full),
            ],
        )
        report["training"] = verify_joint_training(
            full, assets["splits"]["train"], assets["files"], settings, seed=SEED
        )
        report["trained_checkpoint_sha256"] = checkpoint_digest(full)
        stage(
            "export-initial",
            train
            + [
                "--stop-after-step",
                "1",
                "--save-step",
                "1",
                "--zero-learning-rate-control",
                "--output",
                str(output / "initial"),
            ],
        )
        report["initial_control"] = verify_initial_control(output, args.checkpoint, assets)
        report["initial_checkpoint_sha256"] = checkpoint_digest(output / "initial")
        for name in ("initial", "full"):
            stage(f"validate-{name}", [sys.executable, "-m", "cli", "ckpt", "validate", str(output / name)])
            stage(
                f"evaluate-{name}",
                [
                    sys.executable,
                    "-m",
                    "tools.ci.pi05_e2e_evaluation",
                    "--checkpoint",
                    str(output / name),
                    "--dataset",
                    assets["splits"]["external_holdout"]["root"],
                    "--sample-indices",
                    *map(str, settings["sample_indices"]),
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
                    str(settings["inference_steps"]),
                    "--execute-horizon",
                    str(settings["execute_horizon"]),
                    "--open-loop-horizon",
                    str(settings["open_loop_horizon"]),
                    "--require-state-response",
                ],
            )
        report["evaluation"] = json.loads((output / "eval-full/evaluation.json").read_text())
        report["initial_evaluation"] = json.loads((output / "eval-initial/evaluation.json").read_text())
        report["task_learning"] = {
            "measured": True,
            **check_task_learning(report["initial_evaluation"], report["evaluation"], assets, recipe="upstream"),
        }
        if checkpoint_digest(full) != report["trained_checkpoint_sha256"]:
            raise AssertionError("Checkpoint changed during evaluation")
        if checkpoint_digest(output / "initial") != report["initial_checkpoint_sha256"]:
            raise AssertionError("P0 checkpoint changed during evaluation")
        report["passed"] = True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
