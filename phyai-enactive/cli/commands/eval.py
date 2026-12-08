from __future__ import annotations

import argparse
from pathlib import Path

from enactive.core.common.action_chunking import RTC_STRATEGY_CLI_CHOICES
from enactive.runtime.simulator import SIMULATOR_CLIENTS

from ..core.errors import CliError
from ..core.paths import python_executable
from ..core.process import run_process
from .launch import add_normalization_args, registered_server_high_policy_modes, resolve_online_server_env


def eval_data(args) -> int:
    env: dict[str, object | None] = {
        "EVAL_MODEL_PATH": args.checkpoint,
        "EVAL_NORMALIZATION_TASK": getattr(args, "normalization_task", None),
        "EVAL_NORMALIZATION_PATH": getattr(args, "normalization_path", None),
        "EVAL_METADATA_PATH": args.metadata,
        "EVAL_METADATA_CONFIG_PATH": args.metadata_config,
        "EVAL_DATASET_BACKEND": args.dataset_backend,
        "EVAL_DATASET_PATH": args.dataset_path,
        "EVAL_DATA_CONFIG": args.dataset_config,
        "EVAL_PROMPT_PATH": args.prompt,
        "EVAL_CONTEXT_MIX": args.context_mix,
        "EVAL_OUTPUT_DIR": args.output,
        "EVAL_NUM_SAMPLES": args.samples,
        "EVAL_NUM_WORKERS": args.workers,
        "EVAL_NUM_INFERENCE_STEPS": args.inference_steps,
        "EVAL_INFERENCE_RUNTIME": args.inference_runtime,
        "EVAL_SEED": args.seed,
        "EVAL_PI_INIT_MODE": args.pi_init_mode,
        "EVAL_PI_NUM_SAMPLES": args.pi_num_samples,
        "EVAL_PI_SMOOTH_SIGMA": args.pi_smooth_sigma,
        "EVAL_PI_CHUNK_ENSEMBLE": args.pi_chunk_ensemble,
        "EVAL_PI_ACT_LAMBDA": args.pi_act_lambda,
        "EVAL_ACTION_CHUNKING": args.action_chunking,
        "EVAL_RTC_STRATEGY": args.rtc_strategy,
        "EVAL_RTC_MAX_PREFIX_STEPS": args.rtc_max_prefix_steps,
        "EVAL_ACTION_EXECUTE_HORIZON": args.action_execute_horizon,
        "EVAL_SAMPLE_INDICES": ",".join(str(x) for x in args.sample_indices) if args.sample_indices else None,
        "EVAL_DEVICE": args.device,
        "EVAL_SUMMARY_GENERATION": "0" if args.no_summary_generation else None,
        "CUDA_VISIBLE_DEVICES": args.cuda,
    }
    cmd: list[str | Path] = [
        python_executable(args.repo),
        Path(args.repo) / "scripts" / "entrypoints" / "eval" / "eval_trained_data.py",
    ]
    if args.batch:
        cmd.append("--batch_eval")
        if args.gpus is not None:
            cmd.extend(["--num_gpus", str(args.gpus)])
        if args.samples is not None:
            cmd.extend(["--num_samples", str(args.samples)])
        if args.batch_size is not None:
            cmd.extend(["--batch_size", str(args.batch_size)])
        if args.workers is not None:
            cmd.extend(["--num_workers", str(args.workers)])
        if args.seed is not None:
            cmd.extend(["--seed", str(args.seed)])
        if args.no_save_plots:
            cmd.append("--no_save_plots")
    return run_process(args, cmd, env=env, cwd=args.repo)


def eval_closed_loop(args) -> int:
    if not args.prompt:
        command_group = getattr(args, "command", "eval")
        command_name = getattr(args, "eval_command", getattr(args, "online_command", "closed-loop"))
        raise CliError(
            f"enactive {command_group} {command_name} 需要 --prompt，因为 policy_server_eval.sh 要求显式 PROMPT"
        )
    simulator = getattr(args, "simulator", "habitat") or "habitat"
    if simulator in {"hm3d", "ovon"}:
        if args.target != 0 or args.dagger or args.ids:
            raise CliError(f"{simulator.upper()} 单环境入口仅支持 --target 0；子集使用 --episode-indices-file，不支持 DAgger。")
        if not args.env_root or not args.env_python:
            raise CliError(f"{simulator.upper()} 需要显式 --env-root 与 --env-python。")
        if simulator == "ovon" and not args.ovon_scenes_dir:
            raise CliError("OVON 需要显式 --ovon-scenes-dir。")
    out = args.out or str(Path(args.repo) / "outputs" / f"{simulator}_eval" / Path(args.checkpoint).name)
    server_env = resolve_online_server_env(args)
    env: dict[str, object | None] = {
        **server_env,
        "ENACTIVE_CLIENT_BACKEND": simulator,
        "ENACTIVE_SIM_NORMALIZATION_TASK": getattr(args, "normalization_task", None),
        "ENACTIVE_SIM_NORMALIZATION_PATH": getattr(args, "normalization_path", None),
        "OUT": out,
        "PORT": args.port,
        "GPU": args.gpu,
        "TARGET": args.target,
        "IDS": args.ids,
        "ENACTIVE_EVAL_MAX_ATTEMPTS": args.max_attempts,
        "MODEL": args.checkpoint,
        "PROMPT": args.prompt,
        "HABITAT_PYTHON": args.habitat_python,
        "ENACTIVE_SIM_SAVE_SNAPSHOTS": "1" if args.save_snapshots else "0",
        "ENACTIVE_DAGGER_COLLECT": "1" if args.dagger else None,
        "ENACTIVE_DAGGER_DIR": args.dagger_dir,
    }
    if simulator == "hm3d":
        env.update(
            {
                "HM3D_ROOT": args.env_root,
                "HM3D_PYTHON": args.env_python,
                "HM3D_CONFIG": args.env_config,
                "HM3D_PROFILE": args.env_profile,
                "HM3D_NUM_EPISODES": args.num_episodes,
                "HM3D_SPLIT": args.eval_split or "val_mini",
                "HM3D_EPISODE_INDICES_FILE": args.episode_indices_file,
                "HM3D_MAX_STEPS": args.env_max_steps,
                "HM3D_SEED": args.env_seed,
                "HM3D_ACTION_EXECUTE_HORIZON": args.action_execute_horizon,
            }
        )
    elif simulator == "ovon":
        env.update(
            {
                "OVON_ROOT": args.env_root,
                "ENACTIVE_CLIENT_PYTHON": python_executable(args.repo),
                "OVON_PYTHON": args.env_python,
                "OVON_CONFIG": args.env_config,
                "OVON_PROFILE": args.env_profile,
                "OVON_SCENES_DIR": args.ovon_scenes_dir,
                "OVON_SCENE_DATASET_CONFIG": args.ovon_scene_dataset_config,
                "OVON_NUM_EPISODES": args.num_episodes,
                "OVON_SPLIT": args.eval_split or "val_seen",
                "OVON_EPISODE_INDICES_FILE": args.episode_indices_file,
                "OVON_SEED": args.env_seed,
                "OVON_ACTION_EXECUTE_HORIZON": args.action_execute_horizon,
            }
        )
    cmd = ["bash", Path(args.repo) / "scripts" / "entrypoints" / "eval" / "policy_server_eval.sh"]
    return run_process(args, cmd, env=env, cwd=args.repo)


def eval_habitat(args) -> int:
    out = args.out or str(Path(args.repo) / "outputs" / "habitat_eval" / Path(args.checkpoint).name)
    server_env = resolve_online_server_env(args)
    cmd: list[str | Path] = [
        python_executable(args.repo),
        "-m",
        "enactive.evaluation.online.habitat_pool",
        args.checkpoint,
        "--repo",
        args.repo,
        "--prompt",
        args.prompt,
        "--output",
        out,
        "--gpus",
        *[str(gpu) for gpu in args.gpus],
        "--workers-per-gpu",
        str(args.workers_per_gpu),
        "--policy-servers-per-gpu",
        str(args.policy_servers_per_gpu),
        "--policy-cpu-threads",
        str(args.policy_cpu_threads),
        "--policy-inference-concurrency",
        str(args.policy_inference_concurrency),
        "--base-port",
        str(args.base_port),
        "--target",
        str(args.target),
        "--ids",
        args.ids,
        "--habitat-config",
        args.habitat_config,
        "--eval-split",
        args.eval_split,
        "--success-distance",
        str(args.success_distance),
    ]
    for resume_path in args.resume_from:
        cmd.extend(["--resume-from", resume_path])
    if args.habitat_python:
        cmd.extend(["--habitat-python", args.habitat_python])
    if args.save_snapshots:
        cmd.append("--save-snapshots")
    for field in ("normalization_task", "normalization_path"):
        value = getattr(args, field, None)
        if value:
            cmd.extend(["--" + field.replace("_", "-"), str(value)])
    return run_process(args, cmd, env=server_env, cwd=args.repo)


def eval_evtbench(args) -> int:
    out = args.out or str(Path(args.repo) / "outputs" / "evtbench_eval" / Path(args.checkpoint).name / args.suite)
    server_env = resolve_online_server_env(args)
    evtbench_root = Path(args.evtbench_root)
    if not evtbench_root.is_absolute():
        evtbench_root = Path(args.repo) / evtbench_root
    evtbench_python = Path(args.repo) / Path(args.evtbench_python or ".venv/bin/python").expanduser()
    cmd: list[str | Path] = [
        python_executable(args.repo),
        "-m",
        "enactive.evaluation.online.evtbench_pool",
        args.checkpoint,
        "--repo",
        args.repo,
        "--prompt",
        args.prompt,
        "--output",
        out,
        "--suite",
        args.suite,
        "--gpus",
        *[str(gpu) for gpu in args.gpus],
        "--workers-per-gpu",
        str(args.workers_per_gpu),
        "--policy-servers-per-gpu",
        str(args.policy_servers_per_gpu),
        "--policy-cpu-threads",
        str(args.policy_cpu_threads),
        "--policy-inference-concurrency",
        str(args.policy_inference_concurrency),
        "--base-port",
        str(args.base_port),
        "--target",
        str(args.target),
        "--evtbench-root",
        evtbench_root,
        "--evtbench-python",
        evtbench_python,
    ]
    if args.action_execute_horizon is not None:
        cmd.extend(["--action-execute-horizon", str(args.action_execute_horizon)])
    if args.camera_profile:
        camera_profile = Path(args.camera_profile)
        if not camera_profile.is_absolute():
            camera_profile = Path(args.repo) / camera_profile
        cmd.extend(["--camera-profile", camera_profile.resolve()])
    for resume_path in args.resume_from:
        cmd.extend(["--resume-from", resume_path])
    if args.save_snapshots:
        cmd.append("--save-snapshots")
    for field in ("normalization_task", "normalization_path"):
        value = getattr(args, field, None)
        if value:
            cmd.extend(["--" + field.replace("_", "-"), str(value)])
    return run_process(args, cmd, env=server_env, cwd=args.repo)


def eval_hm3d(args) -> int:
    out = args.out or str(Path(args.repo) / "outputs" / "hm3d_eval" / Path(args.checkpoint).name)
    server_env = resolve_online_server_env(args)
    hm3d_root = Path(args.hm3d_root).resolve()
    hm3d_python = Path(args.hm3d_python).resolve()
    cmd = [
        python_executable(args.repo),
        "-m",
        "enactive.evaluation.online.hm3d_pool",
        args.checkpoint,
        "--repo",
        args.repo,
        "--prompt",
        args.prompt,
        "--output",
        out,
        "--gpus",
        *[str(gpu) for gpu in args.gpus],
        "--hm3d-root",
        hm3d_root,
        "--hm3d-python",
        hm3d_python,
        "--hm3d-config",
        args.hm3d_config,
        "--eval-split",
        args.eval_split,
        "--workers-per-gpu",
        str(args.workers_per_gpu),
        "--policy-servers-per-gpu",
        str(args.policy_servers_per_gpu),
        "--policy-cpu-threads",
        str(args.policy_cpu_threads),
        "--policy-inference-concurrency",
        str(args.policy_inference_concurrency),
        "--base-port",
        str(args.base_port),
        "--target",
        str(args.target),
        "--env-seed",
        str(args.env_seed),
        "--action-execute-horizon",
        str(args.action_execute_horizon),
    ]
    if args.hm3d_profile:
        cmd.extend(["--hm3d-profile", args.hm3d_profile])
    if args.env_max_steps is not None:
        cmd.extend(["--env-max-steps", str(args.env_max_steps)])
    if args.episode_indices:
        cmd.extend(["--episode-indices", *[str(i) for i in args.episode_indices]])
    if args.save_snapshots:
        cmd.append("--save-snapshots")
    for resume_path in args.resume_from:
        cmd.extend(["--resume-from", resume_path])
    for field in ("normalization_task", "normalization_path"):
        value = getattr(args, field, None)
        if value:
            cmd.extend(["--" + field.replace("_", "-"), str(value)])
    return run_process(args, cmd, env=server_env, cwd=args.repo)


def eval_ovon(args) -> int:
    out = args.out or str(Path(args.repo) / "outputs" / "ovon_eval" / Path(args.checkpoint).name)
    server_env = resolve_online_server_env(args)
    cmd: list[str | Path] = [
        python_executable(args.repo),
        "-m",
        "enactive.evaluation.online.ovon_pool",
        args.checkpoint,
        "--repo",
        args.repo,
        "--prompt",
        args.prompt,
        "--output",
        out,
        "--gpus",
        *[str(gpu) for gpu in args.gpus],
        "--ovon-data-root",
        Path(args.ovon_data_root).resolve(),
        "--ovon-python",
        Path(args.ovon_python).resolve(),
        "--ovon-scenes-dir",
        Path(args.ovon_scenes_dir).resolve(),
        "--eval-split",
        args.eval_split,
        "--workers-per-gpu",
        str(args.workers_per_gpu),
        "--policy-servers-per-gpu",
        str(args.policy_servers_per_gpu),
        "--policy-cpu-threads",
        str(args.policy_cpu_threads),
        "--policy-inference-concurrency",
        str(args.policy_inference_concurrency),
        "--base-port",
        str(args.base_port),
        "--target",
        str(args.target),
        "--env-seed",
        str(args.env_seed),
        "--action-execute-horizon",
        str(args.action_execute_horizon),
    ]
    for flag, value in (
        ("--ovon-config", args.ovon_config),
        ("--ovon-profile", args.ovon_profile),
        ("--ovon-scene-dataset-config", args.ovon_scene_dataset_config),
    ):
        if value:
            cmd.extend([flag, value])
    if args.episode_indices:
        cmd.extend(["--episode-indices", *[str(i) for i in args.episode_indices]])
    if args.save_snapshots:
        cmd.append("--save-snapshots")
    for resume_path in args.resume_from:
        cmd.extend(["--resume-from", resume_path])
    for field in ("normalization_task", "normalization_path"):
        value = getattr(args, field, None)
        if value:
            cmd.extend(["--" + field.replace("_", "-"), str(value)])
    return run_process(args, cmd, env=server_env, cwd=args.repo)


def eval_droid(args) -> int:
    """启动统一 policy server 和 DROID websocket client bridge。

    另起 IsaacSim 仿真端 (sim-evals 的 run_eval.py) 连接 bridge。
    完整闭环流程见 docs/training/droid_sim.md。
    """
    env: dict[str, object | None] = {"CUDA_VISIBLE_DEVICES": args.cuda}
    cmd: list[str | Path] = [
        python_executable(args.repo),
        Path(args.repo) / "scripts" / "entrypoints" / "eval" / "eval_droid_server.py",
        "--model-path",
        args.checkpoint,
        "--port",
        str(args.port),
        "--embodiment",
        args.embodiment,
    ]
    if args.inference_runtime:
        cmd.extend(("--inference-runtime", args.inference_runtime))
    return run_process(args, cmd, env=env, cwd=args.repo)


def add_closed_loop_args(parser: argparse.ArgumentParser, *, include_simulator: bool) -> None:
    add_normalization_args(parser)
    parser.add_argument("checkpoint")
    parser.add_argument(
        "--high-policy",
        choices=("off", *registered_server_high_policy_modes()),
        help="可选 provider 覆盖；常规由 --high-policy-config 的 provider 选择。",
    )
    parser.add_argument("--high-policy-config", help="High Policy YAML 配置。")
    if include_simulator:
        parser.add_argument(
            "--simulator",
            choices=SIMULATOR_CLIENTS,
            default="habitat",
            help="client backend；有本机 clients/<name>.sh 时自动拉起 client，否则只启动 server 等远端连接。",
        )
    parser.add_argument("--prompt", required=True, help="policy_server_eval.sh 必需的 prompt 文件。")
    parser.add_argument("--out", help="输出目录；默认 outputs/<simulator>_eval/<checkpoint-name>。")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument(
        "--target", type=int, default=0, help="期望 episode/result 数；0 表示让本机 client hook 跑完整一次。"
    )
    parser.add_argument("--ids", default="", help="episode id 列表；为空表示不限制 episode。")
    parser.add_argument("--max-attempts", type=int, default=3, help="本机 client/server 最大尝试次数。")
    parser.add_argument("--habitat-python", help="Habitat 本机 client hook 使用的 Python；非 Habitat 后端忽略。")
    parser.add_argument("--env-root", help="native benchmark 数据根目录。")
    parser.add_argument("--env-python", help="隔离 Habitat Python。")
    parser.add_argument("--env-config", help="native benchmark task YAML。")
    parser.add_argument("--env-profile", help="共享相机 overlay YAML。")
    parser.add_argument("--ovon-scenes-dir", help="OVON 使用的 HM3D scene_datasets 根目录。")
    parser.add_argument("--ovon-scene-dataset-config", help="OVON basis scene dataset config；默认从 scenes dir 推导。")
    parser.add_argument("--num-episodes", type=int, default=3, help="native benchmark 单次 pass 的 episode 数量。")
    parser.add_argument("--episode-indices-file", help="native dataset 索引 JSON 列表。")
    parser.add_argument("--eval-split", help="benchmark split；HM3D 默认 val_mini，OVON 默认 val_seen。")
    parser.add_argument("--env-seed", type=int, default=7)
    parser.add_argument("--env-max-steps", type=int, help="HM3D 环境动作数上限；默认 500，每动作 1 秒模拟时间，无 episode 墙钟时间上限。")
    parser.add_argument("--action-execute-horizon", type=int, default=8)
    parser.add_argument(
        "--save-snapshots",
        action="store_true",
        help="保存每次 policy decision 的完整、非冗余调试快照；默认只保存必要结果。",
    )
    parser.add_argument("--dagger", action="store_true")
    parser.add_argument("--dagger-dir")


def add_insight_pool_args(parser: argparse.ArgumentParser) -> None:
    from enactive.evaluation.online.insight import add_pool_args
    add_pool_args(parser)
    parser.add_argument("--high-policy", choices=("off",), default="off")
    parser.add_argument("--high-policy-config")


def eval_insight(args) -> int:
    cmd = [python_executable(args.repo), "-m", "enactive.evaluation.online.insight", args.checkpoint,
           "--repo", args.repo, "--gpus", *map(str, args.gpus)]
    for field in ("prompt", "output", "insight_root", "insight_python", "insight_config", "scene_datasets",
                  "ids", "target", "workers_per_gpu", "policy_servers_per_gpu", "policy_cpu_threads",
                  "policy_inference_concurrency", "base_port", "normalization_task", "normalization_path"):
        value = getattr(args, field)
        if value is not None:
            cmd.extend(["--" + field.replace("_", "-"), str(value)])
    for value in args.resume_from:
        cmd.extend(["--resume-from", value])
    if args.save_snapshots:
        cmd.append("--save-snapshots")
    env = resolve_online_server_env(args)
    return run_process(args, cmd, env=env, cwd=args.repo)


def add_habitat_pool_args(parser: argparse.ArgumentParser) -> None:
    add_normalization_args(parser)
    parser.add_argument("checkpoint")
    parser.add_argument(
        "--high-policy",
        choices=("off", *registered_server_high_policy_modes()),
        help="可选 provider 覆盖；常规由 --high-policy-config 的 provider 选择。",
    )
    parser.add_argument("--high-policy-config", help="High Policy YAML 配置。")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", help="输出目录；默认 outputs/habitat_eval/<checkpoint-name>。")
    parser.add_argument("--gpus", type=int, nargs="+", required=True, help="参与调度的物理 GPU id。")
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument(
        "--policy-servers-per-gpu",
        type=int,
        default=1,
        help="每张 GPU 的 Habitat policy server/模型副本数。",
    )
    parser.add_argument(
        "--policy-cpu-threads",
        type=int,
        default=2,
        help="每个 Habitat 共享 policy server 的 CPU 线程预算。",
    )
    parser.add_argument(
        "--policy-inference-concurrency",
        type=int,
        default=1,
        help="每个 Habitat 共享 policy server 的跨 session 推理并发上限。",
    )
    parser.add_argument("--base-port", type=int, default=9998)
    parser.add_argument("--target", type=int, default=0, help="总 episode 数；0 表示完整 split 或全部 --ids。")
    parser.add_argument("--ids", default="", help="逗号分隔 episode id，支持范围如 70-89。")
    parser.add_argument(
        "--resume-from",
        action="append",
        default=[],
        help="普通动态评测仅接受当前输出目录；省略时也会从该目录的 scheduler_state.json 恢复。",
    )
    parser.add_argument(
        "--habitat-config",
        default="scripts/eval/configs/vln_r2r_no_oracle.yaml",
    )
    parser.add_argument("--eval-split", default="val_unseen")
    parser.add_argument("--habitat-python")
    parser.add_argument("--success-distance", type=float, default=1.0)
    parser.add_argument("--save-snapshots", action="store_true")


def add_hm3d_pool_args(parser: argparse.ArgumentParser) -> None:
    add_normalization_args(parser)
    parser.add_argument("checkpoint")
    parser.add_argument("--high-policy", choices=("off", *registered_server_high_policy_modes()))
    parser.add_argument("--high-policy-config")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out")
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--policy-servers-per-gpu", type=int, default=1)
    parser.add_argument("--policy-cpu-threads", type=int, default=2)
    parser.add_argument("--policy-inference-concurrency", type=int, default=1)
    parser.add_argument("--base-port", type=int, default=9998)
    parser.add_argument("--target", type=int, default=0)
    parser.add_argument("--episode-indices", type=int, nargs="+")
    parser.add_argument("--resume-from", action="append", default=[])
    parser.add_argument("--hm3d-root", required=True)
    parser.add_argument("--hm3d-python", required=True)
    parser.add_argument("--hm3d-config", required=True)
    parser.add_argument("--hm3d-profile", default="")
    parser.add_argument("--eval-split", default="val")
    parser.add_argument("--env-seed", type=int, default=7)
    parser.add_argument("--env-max-steps", type=int)
    parser.add_argument("--action-execute-horizon", type=int, default=8)
    parser.add_argument("--save-snapshots", action="store_true")


def add_ovon_pool_args(parser: argparse.ArgumentParser) -> None:
    add_normalization_args(parser)
    parser.add_argument("checkpoint")
    parser.add_argument("--high-policy", choices=("off", *registered_server_high_policy_modes()))
    parser.add_argument("--high-policy-config")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out")
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--policy-servers-per-gpu", type=int, default=1)
    parser.add_argument("--policy-cpu-threads", type=int, default=2)
    parser.add_argument("--policy-inference-concurrency", type=int, default=1)
    parser.add_argument("--base-port", type=int, default=9998)
    parser.add_argument("--target", type=int, default=0)
    parser.add_argument("--episode-indices", type=int, nargs="+")
    parser.add_argument("--resume-from", action="append", default=[])
    parser.add_argument("--ovon-data-root", required=True)
    parser.add_argument("--ovon-python", required=True)
    parser.add_argument("--ovon-config", default="")
    parser.add_argument("--ovon-profile", default="")
    parser.add_argument("--ovon-scenes-dir", required=True)
    parser.add_argument("--ovon-scene-dataset-config", default="")
    parser.add_argument(
        "--eval-split",
        choices=("val_seen", "val_unseen_easy", "val_unseen_hard"),
        default="val_seen",
    )
    parser.add_argument("--env-seed", type=int, default=7)
    parser.add_argument("--action-execute-horizon", type=int, default=8)
    parser.add_argument("--save-snapshots", action="store_true")


def add_evtbench_pool_args(parser: argparse.ArgumentParser) -> None:
    add_normalization_args(parser)
    parser.add_argument("checkpoint")
    parser.add_argument(
        "--high-policy",
        choices=("off", *registered_server_high_policy_modes()),
        help="可选 provider 覆盖；常规由 --high-policy-config 的 provider 选择。",
    )
    parser.add_argument("--high-policy-config", help="High Policy YAML 配置。")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--suite", choices=("stt", "dt", "at"), required=True)
    parser.add_argument("--out", help="输出目录；默认 outputs/evtbench_eval/<checkpoint-name>/<suite>。")
    parser.add_argument("--gpus", type=int, nargs="+", required=True, help="参与调度的物理 GPU id。")
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument(
        "--policy-servers-per-gpu",
        type=int,
        default=1,
        help="每张 GPU 的 EVTBench policy server/模型副本数。",
    )
    parser.add_argument(
        "--policy-cpu-threads",
        type=int,
        default=2,
        help="每个 EVTBench policy server 的 CPU 线程预算。",
    )
    parser.add_argument(
        "--policy-inference-concurrency",
        type=int,
        default=1,
        help="每个 EVTBench policy server 的推理并发上限。",
    )
    parser.add_argument("--base-port", type=int, default=9998)
    parser.add_argument("--target", type=int, default=0, help="整个 suite 的 episode 总数；0 表示完整 val split。")
    parser.add_argument(
        "--resume-from",
        action="append",
        default=[],
        help="普通动态评测仅接受当前输出目录；省略时也会从该目录的 scheduler_state.json 恢复。",
    )
    parser.add_argument("--evtbench-root", default="benchmarks/EVTBench")
    parser.add_argument("--evtbench-python")
    parser.add_argument(
        "--camera-profile",
        help="EVTBench 相机 profile YAML；固定每步视角、真实离地高度和渲染 HFOV。",
    )
    parser.add_argument(
        "--action-execute-horizon",
        type=int,
        default=None,
        help="可选 client 执行窗口覆盖；默认由 server 取 checkpoint action Horizon 的一半。",
    )
    parser.add_argument("--save-snapshots", action="store_true")


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="eval_command", required=True)

    p_data = sub.add_parser("data", help="在训练数据/metadata 数据集上做 open-loop eval。")
    p_data.add_argument("checkpoint")
    p_data.add_argument(
        "--batch",
        action="store_true",
        help="使用导航 pose 的多 GPU batch eval；joint-position 操作评测使用默认物理 evaluator。",
    )
    p_data.add_argument("--gpus", type=int, help="batch eval GPU 数。")
    p_data.add_argument("--samples", type=int, help="评测样本数。")
    p_data.add_argument("--batch-size", type=int, help="batch eval 每 GPU batch size。")
    p_data.add_argument("--workers", type=int, help="DataLoader workers。")
    p_data.add_argument("--seed", type=int, help="样本选择和推理随机种子。")
    p_data.add_argument(
        "--output",
        help="最终输出目录；未指定时按 checkpoint、数据集和评估模式生成稳定目录。",
    )
    add_normalization_args(p_data)
    p_data.add_argument("--metadata", help="写入 EVAL_METADATA_PATH。")
    p_data.add_argument("--metadata-config", help="写入 EVAL_METADATA_CONFIG_PATH。")
    p_data.add_argument(
        "--dataset-backend",
        choices=["auto", "trajectory", "vqa", "mixed", "trajectory_dataset", "vqa_dataset"],
        help="写入 EVAL_DATASET_BACKEND。",
    )
    p_data.add_argument("--dataset-path", help="只评测某个数据集路径，写入 EVAL_DATASET_PATH。")
    p_data.add_argument("--dataset-config", help="配合 --dataset-path 覆盖 trajectory profile。")
    p_data.add_argument("--prompt", help="写入 EVAL_PROMPT_PATH。")
    p_data.add_argument("--context-mix", help="写入 EVAL_CONTEXT_MIX，例如 none=1.0。")
    p_data.add_argument("--inference-steps", type=int, help="推理步数。默认使用 checkpoint 声明的值，未声明时使用 4 步。")
    p_data.add_argument(
        "--inference-runtime",
        help="机械臂开环的可选推理配置；默认 bf16 计算和 eager 执行。",
    )
    p_data.add_argument(
        "--pi-init-mode",
        choices=["gaussian", "zero"],
        help="写入 EVAL_PI_INIT_MODE；控制 Pi/FM 推理初始 latent。默认跟 checkpoint/config，当前可比口径应为 full-padded Gaussian；zero 只作诊断。",
    )
    p_data.add_argument(
        "--pi-num-samples", type=int, help="写入 EVAL_PI_NUM_SAMPLES；Pi/FM 独立 denoise 次数平均，默认 1。"
    )
    p_data.add_argument(
        "--pi-smooth-sigma", type=float, help="写入 EVAL_PI_SMOOTH_SIGMA；Pi/FM 预测后时间平滑，默认 0。"
    )
    p_data.add_argument(
        "--pi-chunk-ensemble", type=int, help="写入 EVAL_PI_CHUNK_ENSEMBLE；Pi/FM chunk ensemble 次数，默认 1。"
    )
    p_data.add_argument(
        "--pi-act-lambda", type=float, help="写入 EVAL_PI_ACT_LAMBDA；chunk ensemble 的 ACT 衰减系数，默认 0.1。"
    )
    p_data.add_argument("--sample-indices", type=int, nargs="+", help="显式样本 index 列表。")
    p_data.add_argument(
        "--action-chunking",
        choices=("auto", "sync", "rtc"),
        default="auto",
        help="open-loop action chunk 模式；RTC 使用同 episode 的上一预测后缀，不使用 GT 前缀。",
    )
    p_data.add_argument(
        "--rtc-strategy",
        choices=RTC_STRATEGY_CLI_CHOICES,
        default="auto",
        help="RTC 策略；trained-prefix 使用训练过的 action prefix，training-free 使用推理期 guidance。",
    )
    p_data.add_argument(
        "--rtc-max-prefix-steps",
        type=int,
        help="RTC overlap 前缀上限；trained-prefix 仍受 checkpoint 训练上限约束，training-free 默认 5。",
    )
    p_data.add_argument(
        "--action-execute-horizon",
        type=int,
        help="RTC open-loop 每个 chunk 的执行窗口；默认 checkpoint action horizon 的一半。",
    )
    p_data.add_argument("--device", help="写入 EVAL_DEVICE。")
    p_data.add_argument("--cuda", help="写入 CUDA_VISIBLE_DEVICES。")
    p_data.add_argument("--no-summary-generation", action="store_true", help="写入 EVAL_SUMMARY_GENERATION=0。")
    p_data.add_argument("--no-save-plots", action="store_true", help="batch eval 关闭图像保存。")
    p_data.set_defaults(func=eval_data)

    p_droid = sub.add_parser(
        "droid",
        help="启动统一 policy server 和 DROID websocket client bridge；供 sim-evals 连接。",
    )
    p_droid.add_argument(
        "checkpoint",
        nargs="?",
        default="output/policy-generator-droid",
        help="generator checkpoint 目录 (含 experiment_cfg/metadata.json)。",
    )
    p_droid.add_argument("--port", type=int, default=8000, help="websocket 监听端口。")
    p_droid.add_argument("--embodiment", default="oxe_droid", help="embodiment tag (DROID 用 oxe_droid)。")
    p_droid.add_argument("--inference-runtime", help="可选的部署配置 YAML。")
    p_droid.add_argument("--cuda", help="写入 CUDA_VISIBLE_DEVICES。")
    p_droid.set_defaults(func=eval_droid)
