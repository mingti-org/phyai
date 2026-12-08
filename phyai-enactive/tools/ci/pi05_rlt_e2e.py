"""Real LIBERO RLT canary starting from a verified pi05 SFT CI artifact."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import yaml

from enactive.core.config.yaml_io import read_yaml_mapping
from tools.ci.pi05_e2e import (
    RECIPES as SFT_RECIPES,
    REPORT_SCHEMA as SFT_REPORT_SCHEMA,
    SEED,
    TOPOLOGY,
    check_baseline,
    checkpoint_digest,
    config_digests,
    source_digest,
)


RECIPES = {
    "smoke": {
        "representation_steps": 2,
        "batch_size": 1,
        "episodes": 2,
        "warmup_episodes": 1,
        "split_episode": 1,
        "updates_per_episode": 4,
        "evaluation_episodes": 2,
        "evaluation_offset": 2,
        "trials_per_task": 4,
    },
    "learning": {
        "representation_steps": 256,
        "batch_size": 4,
        "episodes": 30,
        "warmup_episodes": 5,
        "split_episode": 15,
        "updates_per_episode": 64,
        "evaluation_episodes": 10,
        "evaluation_offset": 40,
        "trials_per_task": 50,
    },
}


LIBERO_RLT_HEAD = {
    "component_type": "rlt_actor_critic",
    "component_version": 1,
    "actor": {"output_activation": "tanh", "action_std": 0.002},
    "critic": {"input_projection": None},
}


def verify_sft_output(
    sft: Path,
    *,
    recipe: str,
    initialization: str,
    checkpoint_sha256: str,
    allow_calibration: bool = False,
) -> dict:
    """Admit only the exact SFT recipe, initializer, configurations and weights."""
    source = json.loads((sft / "report.json").read_text())
    if source.get("schema") != SFT_REPORT_SCHEMA or source.get("passed") is not True:
        raise ValueError("RLT requires a completed SFT CI report with the current receipt schema")
    baseline = source.get("baseline", {})
    if baseline.get("passed") is not True and not (allow_calibration and baseline.get("recorded")):
        raise ValueError("RLT requires an SFT result verified against a reviewed baseline; calibration is explicit")
    settings = SFT_RECIPES[recipe]
    expected = {
        "recipe": recipe,
        "recipe_settings": settings,
        "seed": SEED,
        "steps": settings["steps"],
        "split_step": settings["split_step"],
        "initialization": initialization,
        "reference_checkpoint_sha256": checkpoint_sha256,
    }
    for key, value in expected.items():
        if source.get(key) != value:
            raise ValueError(f"SFT receipt differs from the requested RLT suite: {key}")
    if recipe == "learning" and (initialization != "random" or not source.get("task_learning", {}).get("proven")):
        raise ValueError("RLT learning requires verified task learning from the random SFT recipe")
    if source.get("config_sha256") != config_digests(sft):
        raise ValueError("SFT training configurations differ from the accepted receipt")
    if checkpoint_digest(sft / "full") != source.get("trained_checkpoint_sha256"):
        raise ValueError("The SFT checkpoint differs from the artifact that passed its learning/evaluation gates")
    return source


def verify_sft_assets(source: dict, assets: dict) -> None:
    """Require the same verified bytes and selections after relocating downloads."""
    for key in ("dataset", "dataset_revision", "libero_revision", "suite", "task_id"):
        if source[key] != assets[key]:
            raise ValueError(f"Recreated SFT assets differ: {key}")
    for manifest in (source, assets):
        if not manifest["files"] or not manifest["splits"]:
            raise ValueError("SFT assets require source checksums and split selections")
    if {key: value["sha256"] for key, value in source["files"].items()} != {
        key: value["sha256"] for key, value in assets["files"].items()
    }:
        raise ValueError("Recreated SFT assets differ: source checksums")
    selections = [
        {
            name: {key: value for key, value in split.items() if key != "root"}
            for name, split in manifest["splits"].items()
        }
        for manifest in (source, assets)
    ]
    if selections[0] != selections[1]:
        raise ValueError("Recreated SFT assets differ: split selections")
    if source.get("normalization", {}).get("sha256") != assets.get("normalization", {}).get("sha256"):
        raise ValueError("Recreated SFT assets differ: normalization")


def representation_configs(sft: Path, output: Path, *, dataset: Path) -> tuple[Path, Path, Path]:
    from enactive.core.checkpoint.loading import resolve_prompt_path

    model = read_yaml_mapping(sft / "model.yaml")
    runtime = yaml.safe_load((sft / "runtime.yaml").read_text())
    data = yaml.safe_load((sft / "data.yaml").read_text())
    model["model"].pop("model_name_or_path", None)  # Relocated SFT receipts may predate explicit --init.
    if "rlt" not in model["model"]:
        preset = read_yaml_mapping(
            "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_rlt_mot_attention_qk_softmax_fp32.yaml"
        )
        model["model"]["rlt"] = preset["model"]["rlt"]
    model["model"].pop("rlt_head", None)
    runtime["runtime"].update(
        tune_vlm=False,
        tune_dit=False,
        tune_bridge=False,
        prompt_path=resolve_prompt_path(sft / "full", require_checkpoint=False)[0],
        objectives={"action": 0.0, "representation": 1.0, "language": 0.0},
    )
    if len(data["datasets"]) != 1:
        raise ValueError("The SFT CI recipe must contain exactly one training dataset")
    data["datasets"][0].update(path=str(dataset), norm_stats_path=str(dataset / "meta/openpi_norm_stats.json"))
    paths = tuple(output / f"{name}.yaml" for name in ("model", "runtime", "data"))
    for path, value in zip(paths, (model, runtime, data), strict=True):
        path.write_text(yaml.safe_dump(value, sort_keys=False))
    return paths


def online_config(
    feature: Path,
    args: argparse.Namespace,
    *,
    recipe: str = "smoke",
    stage1_model: Path | None = None,
) -> dict:
    """Compose the LIBERO Stage 2 Model from the feature policy, preserving a recorded head."""
    settings = RECIPES[recipe]
    source = (stage1_model or feature.parent / "model.yaml").resolve()
    selection: str | dict = str(source)
    if source.is_file():
        declaration = read_yaml_mapping(source)
        if "rlt_head" not in declaration["model"]:
            declaration["model"].pop("model_name_or_path", None)
            declaration["model"]["rlt_head"] = deepcopy(LIBERO_RLT_HEAD)
            selection = declaration
    result = {
        "algorithm": {
            "name": "rlt_ac",
            "q_weight": 0.1,
            "bc_weight": 5.0,
        },
        "model": {
            "model_path": str(feature.resolve()),
            "config": selection,
            "compute_precision": "bf16",
            "parameter_precision": "fp32",
        },
        "rollout": {"mode": "train", "chunk_size": 10, "num_inference_steps": 10},
        "cluster": {"num_nodes": 1, "world_size": 1, "component_placement": "0"},
        "env": {
            "backend": "mujoco",
            "mujoco": {
                "action_encoding": {
                    "version": "direct_affine_v1",
                    "scale": [1.0] * 7,
                    "center": [0.0] * 7,
                    "source_to_robot_scale": [1.0] * 7,
                    "source_to_robot_offset": [0.0] * 7,
                },
                "env_profile": "libero",
                "env_config": "libero_spatial",
                "env_root": str(args.libero_root),
                "env_python": str(args.libero_python),
                "env_variant": "standard",
                "proprio_dim": 8,
                "num_episodes": settings["episodes"],
                "trials_per_task": settings["trials_per_task"],
                "seed": SEED,
                "max_episode_steps": 220,
            },
        },
        "training": {
            "experiment_name": "pi05-libero-rlt",
            "seed": SEED,
            "max_episodes": settings["episodes"],
            "batch_size": 4,
            "replay_episodes": settings["episodes"] + settings["warmup_episodes"],
            "updates_per_episode": settings["updates_per_episode"],
            "critic_actor_ratio": 4,
            "export_policy": True,
            "save_video": True,
            "wandb": {"enabled": False},
        },
    }
    if recipe == "learning":
        result["algorithm"].update(gamma=0.995, actor_lr=3e-5, critic_lr=3e-4, reference_dropout_prob=0.0)
        result["training"].update(batch_size=128)
        result["rollout"]["chunk_size"] = 5
    return result


def prepare_actor_fit(raw_features: Path, output: Path, online: dict, validation_ids: list[str]) -> tuple[Path, dict]:
    """Fit encoding range from training teacher outputs, preserving raw targets."""
    import torch
    from enactive.training.rl.common.rlt_feature_contract import episode_feature_contract
    from enactive.training.rl.common.rlt_model_config import bind_episode_model
    from enactive.training.rl.common.rlt_offline_data import RLTFeatureDataset, write_feature_cache

    all_data = RLTFeatureDataset(raw_features)
    training_ids = sorted(set(all_data.episode_ids) - set(validation_ids))
    training = RLTFeatureDataset(raw_features, training_ids)
    if not validation_ids or set(validation_ids) - set(all_data.episode_ids):
        raise ValueError("Actor initialization requires explicit independent holdout episodes")
    inputs = episode_feature_contract(online)
    model = inputs["model_config"]
    cached_head = bind_episode_model(model, all_data.manifest["actor_config"])
    if cached_head != inputs["head_component"] or all_data.manifest["reference_horizon"] != inputs["num_action_chunks"]:
        raise ValueError("Raw actor feature coordinates differ from the selected Stage 1 job")
    width, horizon = inputs["action_dim"], inputs["chunk_size"]
    maximum = torch.zeros(width)
    for row in training:
        maximum = torch.maximum(maximum, row["obs"]["ref_chunk"][:horizon][row["valid_mask"]].abs().amax(0))
    # The physical native range is [-1, 1]. Keep 10% headroom for the raw
    # teacher; a heldout outlier must fail admission rather than alter this fit.
    scale = maximum.clamp_min(1).mul(1.1).tolist()
    physical = {**online["env"]["mujoco"]["action_encoding"], "scale": scale}
    model["rlt_head"]["actor"]["action_std"] = [
        std / size for std, size in zip([0.02] * 6 + [0.005], scale, strict=True)
    ]
    config = bind_episode_model(model, {**inputs, "action_encoding": physical})["actor_config"]
    features = output / "actor-features"

    def rows():
        for index, entry in enumerate(all_data.entries):
            yield {**all_data[index], "episode_id": entry["episode_id"], "frame_index": entry["frame_index"]}

    calibration = {
        "training_episodes": training_ids,
        "training_max_abs_reference": maximum.tolist(),
        "scale": scale,
        "headroom": 1.1,
        "source_cache_digest": all_data.manifest["digest"],
    }
    write_feature_cache(
        rows(),
        features,
        actor_config=config,
        feature=all_data.manifest["feature"],
        reference_horizon=all_data.manifest["reference_horizon"],
        source={**all_data.manifest["source"], "encoding_calibration": calibration},
    )
    fit = {
        "features": str(features),
        "output_dir": str(output / "actor-imitation"),
        "validation_episodes": validation_ids,
        "input_normalization": True,
        "reference_intervention_prob": 0.5,
        "loss_weights": {"action": 1.0, "velocity": 0.0, "acceleration": 0.0},
        "training": {
            "max_steps": 2000,
            "per_device_train_batch_size": 128,
            "learning_rate": 3e-4,
            "save_steps": 1000,
            "logging_steps": 25,
            "seed": SEED,
        },
        "validation": {"max_action_mae": 0.01, "max_action_error": 0.1, "min_reference_response_gain": 0.75},
    }
    path = output / "actor-imitation.yaml"
    path.write_text(yaml.safe_dump(fit, sort_keys=False))
    online["model"]["config"] = {"model": model}
    online["env"]["mujoco"]["action_encoding"] = physical
    return path, calibration


def numerical_signature(report: dict, source: dict, output: Path, online: Path, evaluation: dict) -> dict:
    traces = [json.loads((output / f"representation/training-trace-rank{rank}.json").read_text()) for rank in range(2)]
    updates = [json.loads(line) for line in (online / "training_updates.jsonl").read_text().splitlines()]
    updates = [row for row in updates if "sac/critic_loss" in row]
    return {
        "initializer_sha256": source["initializer_sha256"],
        "seed": SEED,
        "environment": report["environment"],
        "dataset_files": {key: item["sha256"] for key, item in report["assets"]["files"].items()},
        "gpu": json.loads((output / "representation/training-start-rank0.json").read_text())["gpu"],
        "loss": [row["loss"] for rows in traces for row in rows]
        + [row[key] for row in updates for key in ("sac/critic_loss", "sac/actor_loss") if key in row],
        "grad_norm": [row["grad_norm"] for rows in traces for row in rows]
        + [row[key] for row in updates for key in ("critic/grad_norm", "actor/grad_norm") if key in row],
        "open_loop": {
            name: evaluation["open_loop"]["metrics"][name]
            for name in ("mae", "rmse", "normalized_mae", "normalized_rmse")
        },
        "closed_loop": {item["episode_id"]: bool(item["success"]) for item in evaluation["closed_loop"]["episodes"]},
    }


def run(args: argparse.Namespace) -> None:
    if args.recipe == "upstream":
        from tools.ci.pi05_rlt_upstream import run as run_upstream

        return run_upstream(args)
    from tools.ci.pi05_e2e_assets import prepare_assets, prepare_learning_assets, verify_libero_environment
    from tools.ci.pi05_e2e_evaluation import compare_evaluations
    from tools.ci.pi05_rlt_e2e_checks import (
        compare_online_runs,
        export_initial_actor,
        verify_exported_actor,
        verify_frozen_features,
        verify_online_run,
        verify_representation_updates,
        verify_vla_warmup,
    )
    from tools.ci.pi05_rlt_e2e_behavior import assess_rlt_behavior

    sft = args.sft_output.resolve()
    recipe = args.recipe
    source = verify_sft_output(
        sft,
        recipe=recipe,
        initialization=args.initialization,
        checkpoint_sha256=args.checkpoint_sha256,
        allow_calibration=bool(args.record_baseline),
    )
    sft_digest = source["trained_checkpoint_sha256"]
    output = args.output.resolve()
    if sft == output or output in sft.parents:
        raise ValueError("RLT output must not contain the reusable SFT source")
    output.mkdir(parents=True, exist_ok=False)
    settings = RECIPES[recipe]
    episodes, split_episode = settings["episodes"], settings["split_episode"]
    update_budget = settings["updates_per_episode"]
    require_learning = recipe == "learning" or args.require_task_learning
    baseline_path = (
        Path(__file__).parent
        / "fixtures/pi05_e2e"
        / ("rlt-learning-baseline.json" if recipe == "learning" else f"rlt-{source['initialization']}-baseline.json")
    )
    if recipe == "learning" and not args.record_baseline and not baseline_path.is_file():
        raise ValueError(
            "No reviewed RLT learning baseline exists; explicit calibration must first pass task-learning gates"
        )
    report = {
        "schema": "enactive.pi05-rlt-e2e.v2",
        "passed": False,
        "seed": SEED,
        "recipe": recipe,
        "recipe_settings": settings,
        "sft_output": str(sft),
        "sft_report_sha256": hashlib.sha256((sft / "report.json").read_bytes()).hexdigest(),
        "sft_provenance": {
            key: source[key]
            for key in (
                "git_revision",
                "source_sha256",
                "reference_checkpoint_sha256",
                "initializer_sha256",
                "recipe",
                "recipe_settings",
                "initialization",
                "config_sha256",
                "trained_checkpoint_sha256",
            )
        },
        "source_sha256": source_digest(),
        "stages": [],
        "environment": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "accelerate", "safetensors", "ray")
        },
        "scope": "Required mathematical/causal correctness and native execution/recovery; task learning is separately gated in behavior.task_learning",
    }
    environment = {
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
        "ENACTIVE_RLT_TEST_DEVICE": "cuda",
    }

    def stage(name: str, command: list[str]) -> None:
        print(f"[{name}] {' '.join(command)}", flush=True)
        item = {"name": name, "command": command, "started": time.time()}
        report["stages"].append(item)
        with (output / f"{name}.log").open("w") as log:
            result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        item.update(returncode=result.returncode, seconds=time.time() - item["started"])
        if result.returncode:
            print((output / f"{name}.log").read_text()[-12000:], file=sys.stderr)
            raise subprocess.CalledProcessError(result.returncode, command)

    try:
        stage(
            "learning-contract",
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tools/ci/test_rlt_learning_contract.py",
                "--junitxml",
                str(output / "learning-contract.xml"),
            ],
        )
        suites = ET.parse(output / "learning-contract.xml").getroot().findall("testsuite")
        counts = {
            key: sum(int(s.attrib.get(key, 0)) for s in suites) for key in ("tests", "skipped", "failures", "errors")
        }
        if not counts["tests"] or any(counts[key] for key in ("skipped", "failures", "errors")):
            raise AssertionError(f"GPU mathematical/causal contracts must execute without skips: {counts}")
        report["learning_contract"] = {
            "passed": True,
            "device": "cuda",
            **counts,
            "scope": "Independent analytic targets, gradients and controlled reward interventions through production RLinf",
        }
        report["simulator_environment"] = verify_libero_environment(args.libero_root, args.libero_python)
        report["sft_checkpoint_sha256"] = sft_digest
        stage("validate-sft", [sys.executable, "-m", "cli", "ckpt", "validate", str(sft / "full")])
        assets_root = args.assets or output / "assets"
        assets = (
            prepare_learning_assets(assets_root, libero_root=args.libero_root)
            if recipe == "learning"
            else prepare_assets(assets_root)
        )
        verify_sft_assets(source["assets"], assets)
        report["assets"] = assets
        model, runtime, data = representation_configs(sft, output, dataset=Path(assets["splits"]["train"]["root"]))
        feature = output / "representation"
        stage(
            "train-representation",
            [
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
                str(sft / "full"),
                "--model-config",
                str(model),
                "--runtime-config",
                str(runtime),
                "--data-config",
                str(data),
                "--output",
                str(feature),
                "--steps",
                str(settings["representation_steps"]),
                "--save-step",
                str(settings["representation_steps"] // 2),
                "--seed",
                str(SEED),
                "--batch-size",
                str(settings["batch_size"]),
                "--accelerate-config",
                TOPOLOGY,
            ],
        )
        stage("validate-feature", [sys.executable, "-m", "cli", "ckpt", "validate", str(feature)])
        report["representation"] = verify_representation_updates(
            feature, sft / "full", steps=settings["representation_steps"]
        )
        feature_digest = checkpoint_digest(feature)
        report["feature_checkpoint_sha256"] = feature_digest
        template = online_config(feature, args, recipe=recipe, stage1_model=model)
        if recipe == "learning":
            prepare_config = deepcopy(template)
            prepare_config["rollout"]["mode"] = "observe"
            prepare_path = output / "actor-prepare-rl.yaml"
            prepare_path.write_text(yaml.safe_dump(prepare_config, sort_keys=False))
            data_config = yaml.safe_load(data.read_text())
            holdout_entry = deepcopy(data_config["datasets"][0])
            holdout_entry["path"] = assets["splits"]["actor_holdout"]["root"]
            data_config["datasets"].append(holdout_entry)
            actor_data = output / "actor-data.yaml"
            actor_data.write_text(yaml.safe_dump(data_config, sort_keys=False))
            raw_features = output / "actor-raw-features"
            stage(
                "prepare-actor",
                [
                    sys.executable,
                    "-m",
                    "cli",
                    "train",
                    "prepare",
                    "--config",
                    str(prepare_path),
                    "--data",
                    str(actor_data),
                    "--output",
                    str(raw_features),
                    "--device",
                    "cuda",
                    "--stride",
                    "3",
                    "--seed",
                    str(SEED),
                ],
            )
            validation_ids = [
                f"source001-episode{index:06d}" for index in assets["splits"]["actor_holdout"]["episode_ids"]
            ]
            fit_path, report["actor_encoding"] = prepare_actor_fit(raw_features, output, template, validation_ids)
            stage("fit-actor", [sys.executable, "-m", "cli", "train", "--config", str(fit_path)])
            fit_result = json.loads((output / "actor-imitation/result.json").read_text())
            report["actor_initialization"] = fit_result
            if not fit_result["passed"]:
                raise AssertionError("Actor initialization failed its independent episode holdout")
            component = Path(fit_result["component"])
            stage(
                "validate-actor",
                [
                    sys.executable,
                    "-m",
                    "cli",
                    "train",
                    "evaluate-actor",
                    str(component),
                    "--features",
                    str(output / "actor-features"),
                    "--output",
                    str(output / "actor-validation.json"),
                ],
            )
            template["training"].update(actor_init_dir=str(component), require_actor_init=True)
        warmup = deepcopy(template)
        warmup["rollout"]["mode"] = "vla"
        warmup["training"].update(
            output_dir=str(output / "warmup"), max_episodes=settings["warmup_episodes"], export_policy=False
        )
        warmup_path = output / "warmup-rl.yaml"
        warmup_path.write_text(yaml.safe_dump(warmup, sort_keys=False))
        stage(
            "collect-vla-warmup",
            [sys.executable, "-m", "cli", "train", "--config", str(warmup_path), "--python", sys.executable],
        )
        results = list((output / "warmup").glob("*/*/result.json"))
        if len(results) != 1:
            raise AssertionError(f"Expected one completed native VLA collection; found {results}")
        report["warmup"], template["training"]["replay_import"] = verify_vla_warmup(
            results[0].parent, settings["warmup_episodes"]
        )
        replay_import = report["warmup"]["import"]
        runs = {}
        for name, run_episodes in (
            ("full", episodes),
            ("prefix", split_episode),
            ("resumed", episodes),
            ("bc-only", episodes),
        ):
            config = deepcopy(template)
            if name == "bc-only":
                config["algorithm"]["q_weight"] = 0.0
            destination = output / name
            config["training"].update(output_dir=str(destination), max_episodes=run_episodes)
            if name == "resumed":
                config["training"]["resume_dir"] = str(runs["prefix"] / f"checkpoints/round-{split_episode:06d}")
            path = output / f"{name}-rl.yaml"
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            stage(
                f"train-{name}",
                [sys.executable, "-m", "cli", "train", "--config", str(path), "--python", sys.executable],
            )
            results = list(destination.glob("*/*/result.json"))
            if len(results) != 1:
                raise AssertionError(f"Expected one completed native RLT run for {name}; found {results}")
            runs[name] = results[0].parent
            report[name] = verify_online_run(
                runs[name],
                expected_episodes=run_episodes,
                expected_q_weight=config["algorithm"]["q_weight"],
                updates_per_episode=update_budget,
                replay_import=replay_import,
            )
        report["restore"] = compare_online_runs(
            runs["full"],
            runs["prefix"],
            runs["resumed"],
            episodes=episodes,
            split_episode=split_episode,
            updates_per_episode=update_budget,
            replay_import=replay_import,
        )
        from tools.ci.pi05_rlt_e2e_checks import _equal, _snapshot

        full_start = _snapshot(runs["full"] / "checkpoints/round-000000")
        control_start = _snapshot(runs["bc-only"] / "checkpoints/round-000000")
        full_contract = full_start["runner"]["contract_payload"]
        control_contract = control_start["runner"]["contract_payload"]
        if full_contract["version"] != 5 or control_contract["version"] != 5:
            raise AssertionError("Paired episode checkpoints must contain the v5 Model and head component")
        for key in ("model", "head_component"):
            _equal(full_contract[key], control_contract[key], f"bc_control/{key}")
        for key in ("learner", "target", "rollout", "replay_metadata", "replay_index", "trajectories"):
            # The rollout's config digest intentionally includes q_weight.
            if key == "rollout":
                _equal(full_start[key]["rng"], control_start[key]["rng"], "bc_control/rollout_rng")
            else:
                _equal(full_start[key], control_start[key], f"bc_control/{key}")
        report["bc_control"] = {
            "same_initial_model_optimizer_scheduler_rng": True,
            "same_initial_replay": True,
            "replay_import_digest": replay_import["digest"],
            "actual_q_weights": report["bc-only"]["actual_actor_q_weights"],
            "actual_weighted_q": report["bc-only"]["actual_actor_weighted_q"],
        }
        if checkpoint_digest(feature) != feature_digest:
            raise AssertionError("Online RLT changed its frozen feature checkpoint")
        report["frozen_feature_checkpoint_unchanged"] = True
        initial = output / "initial-actor"
        report["initial_actor"] = export_initial_actor(
            feature, runs["full"] / "policy", runs["full"] / "checkpoints/round-000000", initial
        )
        report["initial_actor"]["frozen_features"] = verify_frozen_features(feature, initial, allow_dtype_cast=False)
        for name in ("full", "resumed", "bc-only"):
            checkpoint = runs[name] / "policy"
            report[name]["exported_actor"] = verify_exported_actor(
                checkpoint, runs[name] / f"checkpoints/round-{episodes:06d}"
            )
            report[name]["frozen_features"] = verify_frozen_features(feature, checkpoint, allow_dtype_cast=False)
            stage(f"validate-{name}", [sys.executable, "-m", "cli", "ckpt", "validate", str(checkpoint)])
        heldout = assets["splits"]["external_holdout" if recipe == "learning" else "heldout"]
        for name, checkpoint in (
            ("teacher", sft / "full"),
            ("initial", initial),
            ("full", runs["full"] / "policy"),
            ("resumed", runs["resumed"] / "policy"),
            ("bc-only", runs["bc-only"] / "policy"),
        ):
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
                    *map(str, SFT_RECIPES[recipe].get("sample_indices", [0, 10, 20])),
                    "--libero-root",
                    str(args.libero_root),
                    "--libero-python",
                    str(args.libero_python),
                    "--output",
                    str(output / f"eval-{name}"),
                    "--seed",
                    str(SEED),
                    "--episodes",
                    str(settings["evaluation_episodes"]),
                    "--trials-per-task",
                    str(settings["trials_per_task"]),
                    "--episode-offset",
                    str(settings["evaluation_offset"]),
                    "--suite",
                    "libero_spatial",
                    "--max-steps",
                    "220",
                    "--inference-steps",
                    "10",
                    "--execute-horizon",
                    "5",
                ]
                + (
                    ["--open-loop-horizon", str(SFT_RECIPES[recipe]["open_loop_horizon"])]
                    if recipe == "learning"
                    else []
                ),
            )
        evaluations = [
            json.loads((output / f"eval-{name}/evaluation.json").read_text()) for name in ("full", "resumed")
        ]
        report["evaluation"] = compare_evaluations(*evaluations, max_relative_regression=0.0)
        if not report["evaluation"]["passed"]:
            raise AssertionError("Restored RLT policy changed native LIBERO behavior")
        report["behavior"] = assess_rlt_behavior(
            json.loads((output / "eval-teacher/evaluation.json").read_text()),
            json.loads((output / "eval-initial/evaluation.json").read_text()),
            evaluations[0],
            json.loads((output / "eval-bc-only/evaluation.json").read_text()),
            runs["full"],
            replay_import=replay_import,
        )
        print("[task-learning] " + json.dumps(report["behavior"]["task_learning"]), flush=True)
        if require_learning and not report["behavior"]["task_learning"]["proven"]:
            raise AssertionError(
                "Task-learning gate failed: " + ", ".join(report["behavior"]["task_learning"]["unmet_conditions"])
            )
        report["measurements"] = numerical_signature(report, source, output, runs["full"], evaluations[0])
        if recipe == "learning":
            report["measurements"].update(
                recipe=recipe,
                recipe_settings=settings,
                normalization_sha256=assets["normalization"]["sha256"],
                actor_encoding={
                    key: value for key, value in report["actor_encoding"].items() if key != "source_cache_digest"
                },
            )
        if args.record_baseline:
            baseline = {
                "measurements": report["measurements"],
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
            baseline = json.loads(baseline_path.read_text())
            if (
                recipe == "learning"
                and report["measurements"]["actor_encoding"] != baseline["measurements"]["actor_encoding"]
            ):
                raise AssertionError("RLT teacher encoding calibration differs from the reviewed baseline")
            report["baseline"] = check_baseline(report["measurements"], baseline)
        report["passed"] = True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sft-output", "output", "libero-root", "libero-python"):
        parser.add_argument("--" + name, type=lambda value: Path(value).expanduser().absolute(), required=True)
    parser.add_argument(
        "--recipe",
        choices=(*RECIPES, "upstream"),
        required=True,
        help="Required SFT/RLT recipe; a smoke source cannot satisfy a learning suite",
    )
    parser.add_argument(
        "--initialization",
        choices=("pretrained", "random"),
        required=True,
        help="Required initialization mode of the accepted SFT source",
    )
    parser.add_argument(
        "--checkpoint-sha256",
        required=True,
        help="Reviewed reference initializer digest recorded by the accepted SFT source",
    )
    parser.add_argument(
        "--assets",
        type=Path,
        help="Optional download cache, revalidated before use; defaults to this run's assets directory",
    )
    parser.add_argument(
        "--record-baseline", type=Path, help="Explicit calibration only; CI checks the committed baseline"
    )
    parser.add_argument(
        "--require-task-learning",
        action="store_true",
        help="Also require real reward coverage and heldout improvement over initial and BC-only actors",
    )
    parser.add_argument(
        "--online-episodes",
        type=int,
        default=5000,
        help="Upstream adaptation only: finite collection budget; incomplete warmup cannot establish learning",
    )
    parser.add_argument(
        "--upstream-control-report",
        type=Path,
        help="Upstream adaptation only: actual original ManiSkill Stage2 receipt.json",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
