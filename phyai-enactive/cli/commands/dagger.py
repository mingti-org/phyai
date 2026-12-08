from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from ..core.config import load_yaml
from ..core.errors import CliError
from ..core.output import emit
from ..core.paths import python_executable
from ..core.process import run_process
from ..core.validation import training_checkpoint
from enactive.data.dagger.export import export_sharded_pose_dataset_from_dagger
from enactive.data.dagger.evtbench_replay_teacher import (
    EVTBENCH_REPLAY_TEACHER_LABEL_MODE,
    load_evtbench_replay_teacher_config,
)
from enactive.data.dagger.replay import (
    build_dagger_data_config,
    finalize_dagger_sessions,
    inspect_records,
    merge_records,
)
from enactive.data.dagger.schema import DAGGER_MODES, is_gt_dense_mode, resolve_dagger_config_from_env
from enactive.data.dagger.hm3d_teacher import HM3D_TEACHER_LABEL_MODE
from enactive.data.dagger.ovon_teacher import OVON_TEACHER_LABEL_MODE
from enactive.runtime.inference.navigation.checkpoint_runtime import (
    resolve_hist_token_horizon,
    resolve_trajectory_representation,
    resolve_valid_action_dim,
)
from enactive.runtime.simulator.continuous import default_chunk_execute_horizon

from .benchmark import (
    navbench_command,
    resolve_navbench,
    resolve_navbench_cluster,
    resolve_navbench_config,
    validate_external_dagger_template,
)
from .eval import eval_habitat

DEFAULT_HABITAT_CONFIG = "scripts/eval/configs/vln_r2r_no_oracle.yaml"


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _repo_path(repo: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else repo / path).resolve()


def _episode_ids(value: str) -> tuple[str, ...]:
    episode_ids = tuple(item.strip() for item in str(value).split(",") if item.strip())
    if len(episode_ids) != len(set(episode_ids)):
        raise CliError("--ids must not contain duplicate episode IDs")
    return episode_ids


def _ue_dagger_artifact(args, *, repo: Path, output: Path) -> tuple[Path, str]:
    checkpoint = _repo_path(repo, args.checkpoint)
    prompt = _repo_path(repo, args.prompt)
    config_env = {
        "ENACTIVE_DAGGER_COLLECT": "1",
        "ENACTIVE_DAGGER_DIR": str(output / "dagger_samples"),
        "ENACTIVE_DAGGER_MODE": str(args.mode),
        "ENACTIVE_DAGGER_BETA": str(args.beta or ""),
        "ENACTIVE_DAGGER_EVERY_N": str(args.every_n),
        "ENACTIVE_DAGGER_EXECUTE_CORRECTIONS": "1" if args.execute_corrections else "0",
        "ENACTIVE_DAGGER_SINGLE_STEP_STUDENT": "1" if args.single_step_student else "0",
        "ENACTIVE_DAGGER_TARGET_PATH_LENGTH_M": str(args.target_path_length_m),
        "ENACTIVE_DAGGER_DATASET_FORMAT": str(args.dataset_format),
    }
    try:
        action_horizon = resolve_hist_token_horizon(checkpoint)
        config = resolve_dagger_config_from_env(
            default_output_dir=output / "dagger_samples",
            model_path=str(checkpoint),
            prompt_path=str(prompt),
            trajectory_representation=resolve_trajectory_representation(checkpoint),
            # The navigation server currently constructs MetadataNormalizer
            # with its canonical q99 mode.
            action_norm_mode="q99",
            action_horizon=action_horizon,
            valid_action_dim=resolve_valid_action_dim(checkpoint),
            positive_yaw_action=2,
            nominal_execute_horizon=default_chunk_execute_horizon(action_horizon),
            environ=config_env,
        )
    except (OSError, TypeError, ValueError) as exc:
        raise CliError(f"Cannot build UE DAgger config: {exc}") from exc
    payload = config.canonical_bytes()
    artifact = output / "_runtime" / "dagger_config.json"
    if not getattr(args, "dry_run", False):
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(payload)
    return artifact, hashlib.sha256(payload).hexdigest()


def _collect_ue(args, *, repo: Path, output: Path) -> int:
    if args.mode == "hard_failure" and args.dataset_format != "jsonl":
        raise CliError(
            "UE hard_failure DAgger only produces canonical JSONL; "
            "omit --dataset-format or use --dataset-format jsonl"
        )
    if not args.navbench_config:
        raise CliError("UE DAgger requires --navbench-config")
    cluster_config = resolve_navbench_cluster(args)
    if cluster_config is None:
        raise CliError("UE DAgger requires --navbench-cluster or NAVBENCH_CLUSTER_CONFIG")
    if (
        args.gpus
        or args.workers_per_gpu is not None
        or args.policy_servers_per_gpu != 1
        or args.base_port is not None
    ):
        raise CliError(
            "UE worker and inference resources come from the NavBench config; "
            "omit --gpus, --workers-per-gpu, --policy-servers-per-gpu, and --base-port"
        )
    episode_ids = _episode_ids(args.ids)
    if episode_ids and args.target is not None:
        raise CliError("UE DAgger uses either --ids or --target, not both")
    if not episode_ids and args.target is None:
        raise CliError("UE DAgger requires --target when --ids is omitted")
    limit = None if episode_ids or args.target == 0 else args.target
    if len(args.resume_from) > 1:
        raise CliError("UE DAgger accepts at most one --resume-from directory")

    root, _ = resolve_navbench(args)
    run_config = resolve_navbench_config(root, args.navbench_config)
    validate_external_dagger_template(run_config)
    artifact, digest = _ue_dagger_artifact(args, repo=repo, output=output)

    launch_args = argparse.Namespace(
        repo=repo,
        navbench_python=args.navbench_python,
        navbench_cluster=cluster_config,
        dataset_root=getattr(args, "dataset_root", None),
        preflight=getattr(args, "preflight", False),
        task=None,
        split=None,
        limit=limit,
        benchmark_profile=None,
        startup_timeout_sec=args.startup_timeout_sec,
        run_timeout_sec=args.run_timeout_sec,
        resume_from=(_repo_path(repo, args.resume_from[0]) if args.resume_from else None),
        no_visualize=args.no_visualize,
        dashboard=False,
        query_server_during_oracle=args.query_server_during_oracle,
    )
    command, cwd, env = navbench_command(
        launch_args,
        config=run_config,
        episode_ids=episode_ids,
    )
    env.update(
        {
            "ENACTIVE_CHECKPOINT_PATH": str(_repo_path(repo, args.checkpoint)),
            "ENACTIVE_SIM_PROMPT_PATH": str(_repo_path(repo, args.prompt)),
            "ENACTIVE_DAGGER_PAYLOAD_PATH": str(artifact),
            "ENACTIVE_DAGGER_PAYLOAD_SHA256": digest,
            "NAVBENCH_OUTPUT_ROOT": str(output),
            "ENACTIVE_SIM_SAVE_SNAPSHOTS": "1" if args.save_snapshots else "0",
        }
    )
    exit_code = run_process(args, command, env=env, cwd=cwd)
    if exit_code != 0 or getattr(args, "dry_run", False) or getattr(args, "preflight", False):
        return exit_code
    try:
        summary = finalize_dagger_sessions(output / "dagger_samples")
    except (OSError, TypeError, ValueError) as exc:
        raise CliError(
            f"NavBench completed but UE DAgger replay finalization failed: {exc}"
        ) from exc
    if summary is None:
        emit(
            args,
            {"dagger_replay": None},
            "UE DAgger completed without trainable records.",
        )
        return 0
    emit(
        args,
        {"dagger_replay": summary},
        f"UE DAgger replay: {summary['output']} ({summary['kept']} records)",
    )
    return 0


def merge(args) -> int:
    if getattr(args, "dry_run", False):
        payload = {
            "inputs": args.inputs,
            "output": args.output,
            "correction_only": args.correction_only,
            "sample_window_size": args.sample_window_size,
            "balance_by_failure_type": args.balance_by_failure_type,
        }
        emit(args, payload, json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    try:
        summary = merge_records(
            args.inputs,
            args.output,
            correction_only=args.correction_only,
            sample_window_size=args.sample_window_size,
            balance_by_failure_type=args.balance_by_failure_type,
            seed=args.seed,
            min_corrections=args.min_corrections,
        )
    except Exception as exc:
        raise CliError(str(exc)) from exc
    emit(args, summary, json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def inspect(args) -> int:
    try:
        result = inspect_records(args.input, check_images=not args.no_check_images).to_dict()
    except Exception as exc:
        raise CliError(str(exc)) from exc
    emit(args, result, json.dumps(result, ensure_ascii=False, indent=2))
    if args.min_corrections and int(result["corrections"]) < args.min_corrections:
        raise CliError(
            f"Only {result['corrections']} corrections, below required {args.min_corrections}.",
            exit_code=2,
            payload=result,
        )
    if args.fail_on_missing_images and (
        int(result["missing_images"]) > 0 or int(result["missing_understander_images"]) > 0
    ):
        raise CliError("DAgger records contain missing image paths.", exit_code=2, payload=result)
    return 0


def build_data_config(args) -> int:
    if getattr(args, "dry_run", False):
        payload = {
            "base_data_config": args.base_data_config,
            "dagger_jsonl": args.dagger_jsonl,
            "output": args.output,
            "exclude_base_trajectory": getattr(args, "exclude_base_trajectory", False),
            "correction_only": args.correction_only,
        }
        emit(args, payload, json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    try:
        out = build_dagger_data_config(
            base_data_config=args.base_data_config,
            dagger_jsonl=args.dagger_jsonl,
            output=args.output,
            correction_only=args.correction_only,
            exclude_base_trajectory=getattr(args, "exclude_base_trajectory", False),
        )
    except Exception as exc:
        raise CliError(str(exc)) from exc
    payload = {"output": str(out)}
    emit(args, payload, json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def export_sharded_dataset(args) -> int:
    payload = {
        "input": args.input,
        "output": args.output,
        "fps": args.fps,
        "prefer_global_state": not args.prefer_relative_state,
        "reorigin": not args.no_reorigin,
        "require_gt_dense": not args.allow_non_gt_dense,
        "overwrite": args.overwrite,
        "min_episode_frames": args.min_episode_frames,
    }
    if getattr(args, "dry_run", False):
        emit(args, payload, json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    try:
        summary = export_sharded_pose_dataset_from_dagger(
            args.input,
            args.output,
            fps=args.fps,
            prefer_global_state=not args.prefer_relative_state,
            reorigin=not args.no_reorigin,
            require_gt_dense=not args.allow_non_gt_dense,
            overwrite=args.overwrite,
            min_episode_frames=args.min_episode_frames,
        )
    except Exception as exc:
        raise CliError(str(exc)) from exc
    emit(args, summary, json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def export_evtbench(args) -> int:
    from enactive.data.dagger.evtbench_export import export_evtbench_labels

    if getattr(args, "dry_run", False):
        emit(args, {"inputs": args.inputs, "output_root": args.output_root,
                    "decel_zone_m": args.decel_zone_m}, "EVTBench label export (dry run)")
        return 0
    try:
        result = export_evtbench_labels(args.inputs, args.output_root, decel_zone_m=args.decel_zone_m)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise CliError(str(exc)) from exc
    emit(args, result, json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def visualize(args) -> int:
    cmd = [
        python_executable(args.repo),
        Path(args.repo) / "tools" / "dagger" / "visualize_dagger_trajectory.py",
        args.input,
        "--output",
        args.output,
        "--fps",
        str(args.fps),
        "--dpi",
        str(args.dpi),
        "--trail",
        str(args.trail),
    ]
    if args.episode_id:
        cmd.extend(["--episode-id", args.episode_id])
    if args.list_episodes:
        cmd.append("--list-episodes")
    if args.global_state:
        cmd.append("--global-state")
    if args.gt_dataset:
        cmd.extend(["--gt-dataset", args.gt_dataset])
    if args.no_gt:
        cmd.append("--no-gt")
    if args.no_teacher:
        cmd.append("--no-teacher")
    if args.no_student:
        cmd.append("--no-student")
    if args.static:
        cmd.append("--static")
    return run_process(args, cmd, cwd=args.repo)


def collect(args) -> int:
    repo = Path(args.repo).resolve()
    out = _repo_path(repo, args.output)
    if args.success_distance is not None:
        if args.simulator != "habitat":
            raise CliError("--success-distance is only valid with --simulator habitat", exit_code=2)
        if not math.isfinite(args.success_distance) or args.success_distance <= 0:
            raise CliError("--success-distance must be finite and positive", exit_code=2)
    if args.policy_servers_per_gpu <= 0:
        raise CliError("--policy-servers-per-gpu must be positive", exit_code=2)
    if args.simulator != "evtbench" and args.camera_profile:
        raise CliError("--camera-profile is only valid with --simulator evtbench", exit_code=2)
    if args.simulator == "ue":
        return _collect_ue(args, repo=repo, output=out)
    if getattr(args, "preflight", False) or getattr(args, "dataset_root", None):
        raise CliError("--preflight and --dataset-root are only valid with --simulator ue", exit_code=2)
    if args.simulator == "evtbench" and args.single_step_student:
        raise CliError(
            "EVTBench requires the full h8 spatial lookahead; omit --single-step-student.",
            exit_code=2,
        )
    if args.simulator in {"hm3d", "ovon"}:
        if args.mode != "hard_failure" or not args.execute_corrections:
            raise CliError(
                f"{args.simulator.upper()} DAgger requires --mode hard_failure --execute-corrections.",
                exit_code=2,
            )
        required = (
            {
                "--hm3d-root": args.hm3d_root,
                "--hm3d-python": args.hm3d_python,
                "--hm3d-subset-root": args.hm3d_subset_root,
            }
            if args.simulator == "hm3d"
            else {
                "--ovon-data-root": args.ovon_data_root,
                "--ovon-python": args.ovon_python,
                "--ovon-subset-root": args.ovon_subset_root,
                "--ovon-scenes-dir": args.ovon_scenes_dir,
            }
        )
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise CliError(
                f"{args.simulator.upper()} DAgger requires " + ", ".join(missing),
                exit_code=2,
            )
    if args.simulator == "ovon":
        if args.action_execute_horizon != 8:
            raise CliError("OVON DAgger requires --action-execute-horizon 8.", exit_code=2)
    if args.target is None:
        raise CliError(f"{args.simulator} DAgger requires --target")
    if not args.gpus:
        raise CliError(f"{args.simulator} DAgger requires --gpus")
    workers_per_gpu = args.workers_per_gpu if args.workers_per_gpu is not None else 1
    base_port = args.base_port if args.base_port is not None else 9998
    teacher_label_mode = {
        "habitat": "reference_path" if is_gt_dense_mode(args.mode) else "habitat_replay",
        "evtbench": EVTBENCH_REPLAY_TEACHER_LABEL_MODE,
        "hm3d": HM3D_TEACHER_LABEL_MODE,
        "ovon": OVON_TEACHER_LABEL_MODE,
    }[args.simulator]
    replay_teacher_config = None
    replay_teacher_config_sha256 = ""
    if args.simulator == "evtbench":
        replay_teacher_config = _repo_path(
            repo, args.evtbench_replay_teacher_config
        )
        try:
            _, replay_teacher_config_sha256 = load_evtbench_replay_teacher_config(
                replay_teacher_config
            )
        except (OSError, TypeError, ValueError) as exc:
            raise CliError(f"Cannot load EVTBench replay teacher config: {exc}") from exc
    env = {
        "ENACTIVE_DAGGER_COLLECT": "1",
        "ENACTIVE_DAGGER_MODE": args.mode,
        "ENACTIVE_DAGGER_BETA": args.beta,
        "ENACTIVE_DAGGER_EVERY_N": args.every_n,
        "ENACTIVE_DAGGER_EXECUTE_CORRECTIONS": "1" if args.execute_corrections else "0",
        "ENACTIVE_DAGGER_SINGLE_STEP_STUDENT": "1" if args.single_step_student else "0",
        "ENACTIVE_DAGGER_TARGET_PATH_LENGTH_M": args.target_path_length_m,
        "ENACTIVE_DAGGER_TEACHER_LABEL_MODE": teacher_label_mode,
        "ENACTIVE_DAGGER_REPLAY_TEACHER_CONFIG_PATH": replay_teacher_config,
        "ENACTIVE_DAGGER_REPLAY_TEACHER_CONFIG_SHA256": (
            replay_teacher_config_sha256 or None
        ),
        "HABITAT_DAGGER_TEACHER_MODE": (
            "habitat_replay" if teacher_label_mode == "habitat_replay" else None
        ),
        "ENACTIVE_DAGGER_DATASET_FORMAT": args.dataset_format,
        "ENACTIVE_DAGGER_STOP_AT_FINAL_RADIUS_M": {
            "hm3d": "0.1",
            "ovon": "0.25",
        }.get(args.simulator),
        "HABITAT_QUERY_SERVER_DURING_ORACLE": "1" if args.query_server_during_oracle else None,
    }
    common: list[str | Path] = [
        args.checkpoint,
        "--repo",
        repo,
        "--prompt",
        args.prompt,
        "--output",
        out,
        "--gpus",
        *[str(gpu) for gpu in args.gpus],
        "--workers-per-gpu",
        str(workers_per_gpu),
        "--policy-servers-per-gpu",
        str(args.policy_servers_per_gpu),
        "--policy-cpu-threads",
        str(args.policy_cpu_threads),
        "--policy-inference-concurrency",
        str(args.policy_inference_concurrency),
        "--base-port",
        str(base_port),
        "--target",
        str(args.target),
    ]
    if args.simulator == "habitat":
        habitat_config = args.habitat_config or DEFAULT_HABITAT_CONFIG
        cmd: list[str | Path] = [
            python_executable(args.repo),
            "-m",
            "enactive.evaluation.online.habitat_pool",
            *common,
            "--ids",
            args.ids,
            "--habitat-config",
            habitat_config,
            "--eval-split",
            "train",
            "--mode",
            "dagger",
        ]
        if args.success_distance is not None:
            cmd.extend(["--success-distance", str(args.success_distance)])
    elif args.simulator == "evtbench":
        env["ENACTIVE_DAGGER_DIR"] = "dagger_samples"
        evtbench_root = Path(args.evtbench_root)
        if not evtbench_root.is_absolute():
            evtbench_root = repo / evtbench_root
        evtbench_python = repo / Path(args.evtbench_python or ".venv/bin/python").expanduser()
        cmd = [
            python_executable(args.repo),
            "-m",
            "enactive.evaluation.online.evtbench_pool",
            *common,
            "--suite",
            args.suite,
            "--dataset-split",
            args.dataset_split,
            "--evtbench-root",
            evtbench_root,
            "--evtbench-python",
            evtbench_python,
            "--action-execute-horizon",
            str(args.action_execute_horizon),
            "--replay-teacher-mode",
            EVTBENCH_REPLAY_TEACHER_LABEL_MODE,
            "--replay-teacher-config",
            replay_teacher_config,
            "--replay-teacher-config-sha256",
            replay_teacher_config_sha256,
        ]
        if args.camera_profile:
            camera_profile = _repo_path(repo, args.camera_profile)
            cmd.extend(["--camera-profile", camera_profile])
        for field in ("normalization_task", "normalization_path"):
            value = getattr(args, field, None)
            if value:
                cmd.extend(["--" + field.replace("_", "-"), str(value)])
        if args.ids:
            cmd.extend(
                [
                    "--episode-indices",
                    *[value.strip() for value in args.ids.split(",") if value.strip()],
                ]
            )
    elif args.simulator == "hm3d":
        env["ENACTIVE_DAGGER_DIR"] = "dagger_samples"
        if args.ids:
            try:
                indices = [str(int(value.strip())) for value in args.ids.split(",") if value.strip()]
            except ValueError as exc:
                raise CliError("HM3D --ids must contain comma-separated dataset indices") from exc
        else:
            indices = []
        cmd = [
            python_executable(args.repo),
            "-m",
            "enactive.evaluation.online.hm3d_pool",
            *common,
            "--hm3d-root",
            _repo_path(repo, args.hm3d_root),
            "--hm3d-python",
            _repo_path(repo, args.hm3d_python),
            "--hm3d-config",
            args.hm3d_config,
            "--hm3d-subset-root",
            _repo_path(repo, args.hm3d_subset_root),
            "--eval-split",
            "train",
            "--mode",
            "dagger",
            "--action-execute-horizon",
            str(args.action_execute_horizon),
            "--replay-teacher-mode",
            HM3D_TEACHER_LABEL_MODE,
        ]
        if args.hm3d_profile:
            cmd.extend(["--hm3d-profile", _repo_path(repo, args.hm3d_profile)])
        if args.env_max_steps is not None:
            cmd.extend(["--env-max-steps", str(args.env_max_steps)])
        if indices:
            cmd.extend(["--episode-indices", *indices])
        for field in ("normalization_task", "normalization_path"):
            value = getattr(args, field, None)
            if value:
                cmd.extend(["--" + field.replace("_", "-"), str(value)])
    else:
        env["ENACTIVE_DAGGER_DIR"] = "dagger_samples"
        if args.ids:
            try:
                indices = [str(int(value.strip())) for value in args.ids.split(",") if value.strip()]
            except ValueError as exc:
                raise CliError("OVON --ids must contain comma-separated dataset indices") from exc
        else:
            indices = []
        cmd = [
            python_executable(args.repo),
            "-m",
            "enactive.evaluation.online.ovon_pool",
            *common,
            "--ovon-data-root",
            _repo_path(repo, args.ovon_data_root),
            "--ovon-python",
            _repo_path(repo, args.ovon_python),
            "--ovon-scenes-dir",
            _repo_path(repo, args.ovon_scenes_dir),
            "--ovon-subset-root",
            _repo_path(repo, args.ovon_subset_root),
            "--eval-split",
            "train",
            "--mode",
            "dagger",
            "--action-execute-horizon",
            str(args.action_execute_horizon),
            "--replay-teacher-mode",
            OVON_TEACHER_LABEL_MODE,
        ]
        if args.ovon_config:
            cmd.extend(["--ovon-config", _repo_path(repo, args.ovon_config)])
        if args.ovon_profile:
            cmd.extend(["--ovon-profile", _repo_path(repo, args.ovon_profile)])
        if args.ovon_scene_dataset_config:
            cmd.extend(
                [
                    "--ovon-scene-dataset-config",
                    _repo_path(repo, args.ovon_scene_dataset_config),
                ]
            )
        if indices:
            cmd.extend(["--episode-indices", *indices])
        for field in ("normalization_task", "normalization_path"):
            value = getattr(args, field, None)
            if value:
                cmd.extend(["--" + field.replace("_", "-"), str(value)])
    for resume_path in args.resume_from:
        cmd.extend(["--resume-from", resume_path])
    if args.simulator == "habitat" and args.habitat_python:
        cmd.extend(["--habitat-python", args.habitat_python])
    if args.save_snapshots:
        cmd.append("--save-snapshots")
    return run_process(args, cmd, env=env, cwd=args.repo)


def train(args) -> int:
    checkpoint = training_checkpoint(
        args.repo, args.checkpoint,
        load_yaml(_repo_path(Path(args.repo), args.model_config)),
        load_yaml(_repo_path(Path(args.repo), args.base_data_config)),
        resume=True,
    )
    out = Path(args.output)
    merged = out / "replay" / "dagger_replay.jsonl"
    data_config = out / "configs" / "data_with_dagger.yaml"
    if not getattr(args, "dry_run", False):
        merge_records(
            args.dagger_inputs,
            merged,
            correction_only=args.correction_only,
            sample_window_size=args.sample_window_size,
            balance_by_failure_type=args.balance_by_failure_type,
            seed=args.seed,
            min_corrections=args.min_corrections,
        )
        build_dagger_data_config(
            base_data_config=args.base_data_config,
            dagger_jsonl=merged,
            output=data_config,
            correction_only=args.correction_only,
            exclude_base_trajectory=getattr(args, "exclude_base_trajectory", False),
        )
    env = {
        "MODEL_CONFIG_FILE": args.model_config,
        "DATASET_CONFIG_FILE": data_config,
        "TRAIN_RUNTIME_CONFIG_FILE": args.runtime_config,
        "OUTPUT_DIR": out / "train",
        "INIT_CHECKPOINT": "",
        "RESUME_CHECKPOINT": checkpoint,
        "CUDA_VISIBLE_DEVICES": args.cuda,
        "WANDB_NAME": args.wandb_name,
    }
    if args.accelerate:
        env["ACCELERATE_CONFIG"] = args.accelerate
    cmd = ["bash", Path(args.repo) / "scripts" / "entrypoints" / "train" / "train_enactive.sh"]
    return run_process(args, cmd, env=env, cwd=args.repo)


def eval_cmd(args) -> int:
    args.out = args.output
    return eval_habitat(args)


def iterate(args) -> int:
    cfg = load_yaml(_repo_path(Path(args.repo), args.config))
    unknown = set(cfg) - {"rounds", "output"}
    if unknown:
        raise CliError(f"Unknown DAgger plan fields: {', '.join(sorted(map(str, unknown)))}. Use rounds and output.")
    configured_rounds = cfg.get("rounds", 1)
    configured_output = cfg.get("output", "outputs/dagger/iterate")
    if type(configured_rounds) is not int or configured_rounds <= 0:
        raise CliError("DAgger plan rounds must be a positive integer.")
    if not isinstance(configured_output, str) or not configured_output.strip():
        raise CliError("DAgger plan output must be a nonempty path.")
    rounds = args.rounds if args.rounds is not None else configured_rounds
    if rounds <= 0:
        raise CliError("--rounds must be positive.")
    output_path = args.output if args.output is not None else configured_output
    if not output_path.strip():
        raise CliError("--output must be a nonempty path.")
    output = Path(output_path)
    checkpoint = str(args.checkpoint)
    plan = []
    for round_idx in range(rounds):
        round_dir = output / f"round_{round_idx:03d}"
        collect_dir = round_dir / "collect"
        train_dir = round_dir / "train"
        eval_dir = round_dir / "eval"
        plan.append(
            {
                "round": round_idx,
                "input_checkpoint": checkpoint,
                "collect_dir": str(collect_dir),
                "train_dir": str(train_dir),
                "eval_dir": str(eval_dir),
            }
        )
        checkpoint = str(train_dir / "checkpoint-latest")
    payload = {"rounds": rounds, "output": str(output), "plan": plan}
    if getattr(args, "dry_run", False) or args.plan_only:
        emit(args, payload, json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    raise CliError(
        "enactive dagger iterate currently supports --dry-run/--plan-only only; "
        "run collect/train/eval per round after reviewing the plan.",
        exit_code=2,
        payload=payload,
    )


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="dagger_command", required=True)

    p_inspect = sub.add_parser("inspect", help="检查 DAgger JSONL/schema/images/loss weights。")
    p_inspect.add_argument("input")
    p_inspect.add_argument("--no-check-images", action="store_true")
    p_inspect.add_argument("--fail-on-missing-images", action="store_true")
    p_inspect.add_argument("--min-corrections", type=int, default=0)
    p_inspect.set_defaults(func=inspect)

    p_merge = sub.add_parser("merge", help="合并 DAgger JSONL shards。")
    p_merge.add_argument("inputs", nargs="+")
    p_merge.add_argument("--output", required=True)
    p_merge.add_argument("--correction-only", action="store_true")
    p_merge.add_argument("--min-corrections", type=int, default=0)
    p_merge.add_argument("--sample-window-size", type=int)
    p_merge.add_argument("--balance-by-failure-type", action="store_true")
    p_merge.add_argument("--seed", type=int, default=42)
    p_merge.set_defaults(func=merge)

    p_build = sub.add_parser("build-data-config", help="基于 base data YAML 注入 dagger_jsonl 数据。")
    p_build.add_argument("--base-data-config", required=True)
    p_build.add_argument("--dagger-jsonl", required=True)
    p_build.add_argument("--output", required=True)
    p_build.add_argument(
        "--exclude-base-trajectory",
        action="store_true",
        help="Keep base trajectories as a normalization source and exclude their samples from training batches.",
    )
    p_build.add_argument("--correction-only", action="store_true", default=True)
    p_build.set_defaults(func=build_data_config)

    p_evt_export = sub.add_parser(
        "export-evtbench-labels", help="从同一次 EVTBench 采集导出 PID 标签。",
    )
    p_evt_export.add_argument("inputs", nargs="+", help="已 finalized 的采集索引或目录。")
    p_evt_export.add_argument("--output-root", required=True)
    p_evt_export.add_argument("--decel-zone-m", type=float, default=1.5)
    p_evt_export.set_defaults(func=export_evtbench)

    p_export_sharded = sub.add_parser(
        "export-sharded-dataset",
        help="把 GT-dense DAgger JSONL 后处理成 sharded LeRobot pose-only 目录。",
    )
    p_export_sharded.add_argument("input", help="DAgger JSONL 或包含 all_samples.jsonl 的采集目录。")
    p_export_sharded.add_argument("--output", required=True, help="输出 LeRobot v2.1 pose-only 数据集目录。")
    p_export_sharded.add_argument("--fps", type=int, default=10)
    p_export_sharded.add_argument("--overwrite", action="store_true")
    p_export_sharded.add_argument(
        "--prefer-relative-state", action="store_true", help="优先使用 state_xyzyaw 而不是 global_state_xyzyaw。"
    )
    p_export_sharded.add_argument("--no-reorigin", action="store_true", help="不把每个 episode 第一帧重置为局部原点。")
    p_export_sharded.add_argument(
        "--allow-non-gt-dense", action="store_true", help="允许导出非 gt_dense 记录；普通 hard-failure DAgger 不推荐。"
    )
    p_export_sharded.add_argument("--min-episode-frames", type=int, default=2)
    p_export_sharded.set_defaults(func=export_sharded_dataset)

    p_collect = sub.add_parser("collect", help="启动 policy server + simulator client 采集 DAgger。")
    p_collect.add_argument("checkpoint")
    p_collect.add_argument(
        "--simulator", choices=("habitat", "evtbench", "hm3d", "ovon", "ue"), default="habitat"
    )
    p_collect.add_argument("--prompt", required=True)
    p_collect.add_argument("--output", required=True)
    p_collect.add_argument(
        "--target",
        type=_nonnegative_int,
        help="Episodes to collect when --ids is omitted; 0 means the full split.",
    )
    p_collect.add_argument(
        "--ids",
        default="",
        help="Comma-separated episode ids; omit to collect from the full split.",
    )
    p_collect.add_argument(
        "--habitat-config",
        default=DEFAULT_HABITAT_CONFIG,
        help="Habitat eval config path, relative to Habitat benchmark root unless absolute.",
    )
    p_collect.add_argument("--gpus", type=int, nargs="+")
    p_collect.add_argument("--workers-per-gpu", type=int)
    p_collect.add_argument(
        "--policy-servers-per-gpu",
        type=int,
        default=1,
        help="每张 GPU 的 EVTBench/Habitat policy server/模型副本数。",
    )
    p_collect.add_argument(
        "--policy-cpu-threads",
        type=int,
        default=2,
        help="每个 EVTBench/Habitat 共享 policy server 的 CPU 线程预算。",
    )
    p_collect.add_argument("--base-port", type=int)
    p_collect.add_argument("--resume-from", action="append", default=[])
    p_collect.add_argument("--habitat-python")
    p_collect.add_argument(
        "--success-distance",
        type=float,
        help="Habitat success distance in meters; omitted uses the pool default (1.0).",
    )
    p_collect.add_argument("--suite", choices=("stt", "dt", "at"), default="stt")
    p_collect.add_argument("--dataset-split", choices=("train",), default="train")
    p_collect.add_argument("--evtbench-root", default="benchmarks/EVTBench")
    p_collect.add_argument("--evtbench-python")
    p_collect.add_argument("--hm3d-root")
    p_collect.add_argument("--hm3d-python")
    p_collect.add_argument(
        "--hm3d-config",
        default="benchmarks/HM3D-ObjectNav/configs/benchmark/nav/objectnav/objectnav_v2_hm3d_stretch_challenge.yaml",
    )
    p_collect.add_argument("--hm3d-profile", default="")
    p_collect.add_argument("--hm3d-subset-root")
    p_collect.add_argument("--ovon-data-root")
    p_collect.add_argument("--ovon-python")
    p_collect.add_argument("--ovon-config", default="")
    p_collect.add_argument("--ovon-profile", default="")
    p_collect.add_argument("--ovon-subset-root")
    p_collect.add_argument("--ovon-scenes-dir")
    p_collect.add_argument("--ovon-scene-dataset-config", default="")
    p_collect.add_argument("--env-max-steps", type=int)
    p_collect.add_argument("--normalization-task")
    p_collect.add_argument("--normalization-path")
    p_collect.add_argument(
        "--evtbench-replay-teacher-config",
        default="scripts/configs/dagger/evtbench_pose_replay_teacher.yaml",
        help="Path to the immutable EVTBench replay-teacher contract. The loader validates pinned values and records its digest.",
    )
    p_collect.add_argument(
        "--camera-profile",
        help="EVTBench 相机 profile YAML；eval 与 DAgger 应显式使用同一合同。",
    )
    p_collect.add_argument(
        "--policy-inference-concurrency",
        type=int,
        default=1,
        help="每个 EVTBench/Habitat 共享 policy server 的推理并发上限。",
    )
    p_collect.add_argument(
        "--navbench-config",
        help="UE run template relative to the NavBench submodule.",
    )
    p_collect.add_argument(
        "--navbench-cluster",
        help="UE machine-cluster YAML, relative to the Enactive repository or absolute.",
    )
    p_collect.add_argument("--navbench-python")
    p_collect.add_argument("--dataset-root", type=Path, help="UE only: NavBench dataset parent containing dataset.json")
    p_collect.add_argument("--preflight", action="store_true", help="UE only: validate resources without collecting")
    p_collect.add_argument("--startup-timeout-sec", type=float)
    p_collect.add_argument("--run-timeout-sec", type=float)
    p_collect.add_argument("--no-visualize", action="store_true")
    p_collect.add_argument("--action-execute-horizon", type=int, default=8)
    p_collect.add_argument(
        "--mode",
        default="hard_failure",
        choices=DAGGER_MODES,
        help="DAgger teacher mode. gt_dense writes dense GT-reference trajectory labels each queried step.",
    )
    p_collect.add_argument("--beta")
    p_collect.add_argument("--every-n", type=int, default=1)
    p_collect.add_argument("--execute-corrections", action="store_true")
    p_collect.add_argument("--single-step-student", action="store_true")
    p_collect.add_argument(
        "--target-path-length-m",
        type=float,
        default=1.5,
        help="Future reference path length used to construct teacher labels.",
    )
    p_collect.add_argument(
        "--query-server-during-oracle",
        action="store_true",
        help="Keep querying the policy server while the Habitat or UE oracle executes, so oracle rollout frames are recorded.",
    )
    p_collect.add_argument(
        "--dataset-format",
        default="jsonl",
        choices=["jsonl", "auto", "both", "map", "sharded"],
        help="Online collection sidecar layout. Use jsonl by default; materialize sharded LeRobot data separately.",
    )
    p_collect.add_argument(
        "--save-snapshots",
        action="store_true",
        help="保存完整、非冗余调试快照；默认仅保存训练所需 replay 和图片。",
    )
    p_collect.set_defaults(func=collect)

    p_train = sub.add_parser("train", help="合并 DAgger replay、生成 data config 并启动训练。")
    p_train.add_argument("checkpoint")
    p_train.add_argument("dagger_inputs", nargs="+")
    p_train.add_argument("--output", required=True)
    p_train.add_argument("--base-data-config", required=True)
    p_train.add_argument("--model-config", required=True)
    p_train.add_argument("--runtime-config", required=True)
    p_train.add_argument(
        "--exclude-base-trajectory",
        action="store_true",
        help="Keep base trajectories as a normalization source and exclude their samples from training batches.",
    )
    p_train.add_argument("--correction-only", action="store_true", default=True)
    p_train.add_argument("--sample-window-size", type=int)
    p_train.add_argument("--balance-by-failure-type", action="store_true")
    p_train.add_argument("--min-corrections", type=int, default=1)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--accelerate")
    p_train.add_argument("--cuda")
    p_train.add_argument("--wandb-name")
    p_train.set_defaults(func=train)

    p_eval = sub.add_parser("eval", help="运行 Habitat eval，供 dagger iterate/promotion 使用。")
    p_eval.add_argument("checkpoint")
    p_eval.add_argument("--prompt", required=True)
    p_eval.add_argument("--output", required=True)
    p_eval.add_argument("--gpus", type=int, nargs="+", required=True)
    p_eval.add_argument("--workers-per-gpu", type=int, default=1)
    p_eval.add_argument("--base-port", type=int, default=9998)
    p_eval.add_argument("--target", type=int, default=0)
    p_eval.add_argument("--ids", default="")
    p_eval.add_argument("--resume-from", action="append", default=[])
    p_eval.add_argument("--habitat-config", default=DEFAULT_HABITAT_CONFIG)
    p_eval.add_argument("--eval-split", default="val_unseen")
    p_eval.add_argument("--habitat-python")
    p_eval.add_argument("--success-distance", type=float, default=1.0)
    p_eval.add_argument("--save-snapshots", action="store_true")
    p_eval.set_defaults(func=eval_cmd)

    p_iter = sub.add_parser("iterate", help="生成 round-based DAgger collect/train/eval 计划。")
    p_iter.add_argument("checkpoint")
    p_iter.add_argument("--config", required=True, help="DAgger plan YAML with rounds and output.")
    p_iter.add_argument("--output", help="Override the output root.")
    p_iter.add_argument("--rounds", type=int, help="Override the number of rounds.")
    p_iter.add_argument("--plan-only", action="store_true")
    p_iter.set_defaults(func=iterate)

    p_viz = sub.add_parser("viz", aliases=["visualize"], help="可视化 DAgger trajectory。")
    p_viz.add_argument("input")
    p_viz.add_argument("-o", "--output", default="outputs/dagger/trajectory.gif")
    p_viz.add_argument("--episode-id")
    p_viz.add_argument("--list-episodes", action="store_true")
    p_viz.add_argument("--global-state", action="store_true")
    p_viz.add_argument("--gt-dataset")
    p_viz.add_argument("--no-gt", action="store_true")
    p_viz.add_argument("--fps", type=int, default=4)
    p_viz.add_argument("--dpi", type=int, default=120)
    p_viz.add_argument("--trail", type=int, default=80)
    p_viz.add_argument("--no-teacher", action="store_true")
    p_viz.add_argument("--no-student", action="store_true")
    p_viz.add_argument("--static", action="store_true")
    p_viz.set_defaults(func=visualize)
