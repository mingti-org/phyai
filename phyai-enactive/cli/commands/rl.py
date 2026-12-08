from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from enactive.training.rl.config import load_rl_config, validate_rl_config
from enactive.training.rl.bootstrap import build_setup_command, doctor_checks, run_setup
from enactive.training.rl.run import (
    check_backend_workers,
    cleanup_ray_run,
    ensure_backend_ready,
    launch_rl_run,
    plan_payload,
    print_json,
    resolve_config_path,
    stop_backend_workers,
)
from enactive.training.rl.validation import (
    build_habitat_canary_validation_plan,
    write_validation_manifest,
)

from ..core.config import StoreOnce
from ..core.errors import CliError
from ..core.output import emit, table
from ..core.presets import PresetResolver
from ..core.process import run_process


def _run_cli(action):
    try:
        return action()
    except CliError:
        raise
    except (OSError, RuntimeError, subprocess.CalledProcessError, TimeoutError, ValueError) as exc:
        raise CliError(str(exc)) from exc


def setup(args) -> int:
    def _action() -> int:
        command = build_setup_command(args.repo, group=args.group)
        if args.dry_run:
            emit(args, {"ok": True, "command": command}, command)
            return 0
        run_setup(args.repo, group=args.group)
        emit(
            args,
            {"ok": True, "command": command, "group": args.group},
            f"Synced the uv {args.group} dependency group.",
        )
        return 0

    return _run_cli(_action)


def doctor(args) -> int:
    def _action() -> int:
        checks = doctor_checks(args.repo)
        ok = all(check["ok"] for check in checks)
        rows = [[check["name"], check["ok"], check["detail"]] for check in checks]
        emit(args, {"ok": ok, "checks": checks}, table(["CHECK", "OK", "DETAIL"], rows))
        return 0 if ok else 1

    return _run_cli(_action)


def validate(args) -> int:
    def _action() -> int:
        path = resolve_config_path(args.config, repo_root=args.repo)
        summary = validate_rl_config(load_rl_config(path, repo=args.repo))
        emit(args, {"ok": True, **summary}, f"RL config valid: {summary}")
        return 0

    return _run_cli(_action)


def workers(args) -> int:
    def _action() -> int:
        payload = check_backend_workers(args.config, repo_root=args.repo, timeout=args.timeout)
        emit(
            args,
            payload,
            table(payload["headers"], payload["rows"]),
        )
        return 0 if payload["ok"] else 1

    return _run_cli(_action)


def plan(args) -> int:
    def _action() -> int:
        if args.evaluate and _evaluation_engine(args) == "canary":
            payload = _canary_plan(args).payload()
            emit(args, payload, f"Generated Habitat canary validation command: {payload['command']}")
            return 0
        payload = plan_payload(
            args.config,
            repo_root=args.repo,
            evaluate=args.evaluate,
            generated_dir=args.generated_dir,
            python_executable=getattr(args, "python", None),
        )
        emit(args, payload, f"Generated RLinf config: {payload['generated_config']}\nCommand: {payload['command']}")
        return 0

    return _run_cli(_action)


def readiness(args) -> int:
    def _action() -> int:
        payload = ensure_backend_ready(
            args.config,
            repo_root=args.repo,
            service_only=args.service_only,
            shutdown_after_check=args.shutdown_after_check,
            timeout=args.timeout,
            service_timeout=args.service_timeout,
            request_timeout=args.request_timeout,
        )
        emit(args, payload, f"RL backend workers ready: {payload['workers']}")
        return 0

    return _run_cli(_action)


def launch(args) -> int:
    if args.dry_run:
        return plan(args)
    if args.evaluate and _evaluation_engine(args) == "canary":
        canary_plan = _canary_plan(args)
        manifest = write_validation_manifest(canary_plan)
        emit(
            args,
            {**canary_plan.payload(), "manifest": str(manifest)},
            f"Running Habitat canary validation: {canary_plan.output_dir}",
        )
        return run_process(
            args,
            canary_plan.command,
            env=canary_plan.environment,
            cwd=args.repo,
        )
    return _run_cli(
        lambda: launch_rl_run(
            args.config,
            repo_root=args.repo,
            evaluate=args.evaluate,
            generated_dir=args.generated_dir,
            python_executable=getattr(args, "python", None),
            skip_readiness=args.skip_readiness,
            stop_services=not args.no_stop_services,
        )
    )


def _evaluation_engine(args) -> str:
    engine = str(getattr(args, "engine", "auto") or "auto").lower()
    if engine != "auto":
        return engine
    path = resolve_config_path(args.config, repo_root=args.repo)
    config = load_rl_config(path, repo=args.repo)
    backend = str((config.get("env") or {}).get("backend", "")).lower()
    return "canary" if backend == "habitat" else "rlinf"


def _canary_plan(args):
    return build_habitat_canary_validation_plan(
        args.config,
        repo_root=args.repo,
        output_dir=getattr(args, "out", None),
        checkpoint=getattr(args, "checkpoint", None),
        prompt=getattr(args, "prompt", None),
        port=getattr(args, "port", None),
        gpu=getattr(args, "gpu", None),
        target=getattr(args, "target", None),
        ids=getattr(args, "ids", None),
        habitat_python=getattr(args, "habitat_python", None),
        save_snapshots=bool(getattr(args, "save_snapshots", False)),
    )


def stop_workers(args) -> int:
    def _action() -> int:
        payload = stop_backend_workers(args.config, repo_root=args.repo, services=args.services)
        emit(args, payload, f"Stopped workers: {payload['stopped_workers']}; errors={payload['errors']}")
        return 0 if payload["ok"] else 1

    return _run_cli(_action)


def ray(args) -> int:
    payload = cleanup_ray_run(repo_root=args.repo, stop=args.stop, dry_run=args.dry_run)
    if args.json:
        print_json(payload)
    else:
        emit(args, payload, str(payload))
    return int(payload.get("returncode", 0) or 0)


def export_checkpoint(args) -> int:
    def _action() -> int:
        from enactive.training.rl.checkpoint import export_policy_checkpoint

        output = export_policy_checkpoint(
            base_model=args.base_model,
            checkpoint=args.checkpoint,
            output_dir=args.output,
            global_step=args.global_step,
        )
        emit(
            args,
            {"ok": True, "output": output},
            f"Exported policy checkpoint: {output}",
        )
        return 0

    return _run_cli(_action)


def habitat_farm_supervisor(args) -> int:
    def _action() -> int:
        from enactive.runtime.simulator.remote.habitat.service import serve_supervisor

        return serve_supervisor(
            host=args.host,
            port=args.port,
            project_root=args.project_root,
            log_dir=args.log_dir,
            python_executable=args.python,
        )

    return _run_cli(_action)


def habitat_farm_worker(args) -> int:
    def _action() -> int:
        from enactive.runtime.simulator.remote.habitat.service import serve_worker

        return serve_worker(env_id=args.env_id, host=args.host, port=args.port)

    return _run_cli(_action)


def actor_initialization(args) -> int:
    def action():
        if args.actor_init_command == "prepare":
            from enactive.training.rl.common.rlt_offline_data import prepare_features
            config_path = resolve_config_path(args.config, repo_root=args.repo)
            payload = prepare_features(config_path, args.data, args.output, repo=args.repo,
                                       device=args.device, stride=args.stride, seed=args.seed, dry_run=args.dry_run)
        elif args.actor_init_command == "train":
            from enactive.training.rl.rlt_initialization import train_actor_initialization
            payload = train_actor_initialization(args.config, dry_run=args.dry_run)
        else:
            from enactive.training.rl.rlt_initialization import evaluate_actor_initialization
            payload = evaluate_actor_initialization(args.component, args.features, args.output, dry_run=args.dry_run)
        emit(args, payload, str(payload))
        return 0 if payload.get("passed", True) else 1
    return _run_cli(action)


def offline_actor_critic(args: argparse.Namespace) -> int:
    def action():
        config = resolve_config_path(args.runtime or args.config, repo_root=args.repo)
        if args.offline_command == "prepare":
            from enactive.training.rl.rlt_bc_mc_config import prepare_bc_monte_carlo

            payload = prepare_bc_monte_carlo(
                config, init=args.init, data=args.data, annotations=args.annotations, output=args.output,
                device=args.device, seed=args.seed, dry_run=args.dry_run, repo=args.repo,
            )
        else:
            from enactive.training.rl.rlt_bc_mc import train_bc_monte_carlo

            model_path = PresetResolver(args.repo).resolve("models", args.model).path if args.model is not None else None
            payload = train_bc_monte_carlo(
                config, model_path=model_path, init=args.init, features=args.features,
                output_dir=args.output_dir, dry_run=args.dry_run, repo=args.repo,
            )
        emit(args, payload, str(payload))
        return 0

    return _run_cli(action)


def validate_updates(args) -> int:
    def action():
        from enactive.training.rl.rlinf.rlt_validation import load_replay_validation_config, validate_replay_updates

        seeds = [int(value) for value in args.seeds.split(",")]
        if args.rounds < 2 or not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Replay validation requires at least two rounds and distinct seeds")
        if args.dry_run:
            load_replay_validation_config(args.config, repo_root=args.repo)
            payload = {"config": str(args.config), "output": str(args.output),
                       "seeds": seeds, "rounds": args.rounds, "robot_connected": False}
        else:
            payload = validate_replay_updates(args.config, args.output, repo_root=args.repo,
                                             seeds=seeds, rounds=args.rounds)
        emit(args, payload, str(payload))
        return 0 if payload.get("passed", True) else 1
    return _run_cli(action)


def register_actor_prepare(prepare: argparse.ArgumentParser) -> None:
    prepare.add_argument("--data", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--device", default="cpu")
    prepare.add_argument("--stride", type=int, default=25)
    prepare.add_argument("--seed", type=int, default=1234)
    prepare.set_defaults(func=actor_initialization, actor_init_command="prepare")


def register_actor_evaluate(check: argparse.ArgumentParser) -> None:
    check.add_argument("component", type=Path)
    check.add_argument("--features", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    check.set_defaults(func=actor_initialization, actor_init_command="evaluate")


def register_actor_init(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="actor_init_command", required=True)
    prepare = actions.add_parser("prepare")
    prepare.add_argument("config", type=Path)
    register_actor_prepare(prepare)
    fit = actions.add_parser("train")
    fit.add_argument("config", type=Path)
    fit.set_defaults(func=actor_initialization)
    register_actor_evaluate(actions.add_parser("evaluate"))


def register_offline_actor_critic_prepare(prepare_demo: argparse.ArgumentParser) -> None:
    prepare_demo.add_argument("--init", type=Path, action=StoreOnce, help="Frozen Stage 1 policy checkpoint.")
    prepare_demo.add_argument("--data", type=Path, action=StoreOnce, help="Demonstration Data YAML.")
    prepare_demo.add_argument("--annotations", type=Path, action=StoreOnce,
                              help="Reviewed demonstration intervals.")
    prepare_demo.add_argument("--output", type=Path, action=StoreOnce, help="Output feature cache directory.")
    prepare_demo.add_argument("--device", action=StoreOnce, help="Feature extraction device.")
    prepare_demo.add_argument("--seed", type=int, action=StoreOnce, help="Feature extraction seed (default: 1234).")
    prepare_demo.set_defaults(func=offline_actor_critic, offline_command="prepare")


def register_offline_actor_critic_fit(fit_demo: argparse.ArgumentParser, *, config: dict | None = None) -> None:
    if config is None or "recipe" in config.get("runtime", {}):
        fit_demo.add_argument("--model", action=StoreOnce, required=config is not None, metavar="MODEL",
                              help="Stage 2 Model preset or YAML with the matching frozen policy and model.rlt_head (e.g. pi05-rlt-actor-critic).")
    fit_demo.add_argument("--init", type=Path, action=StoreOnce, help="Frozen Stage 1 policy checkpoint used for the cache.")
    fit_demo.add_argument("--features", type=Path, action=StoreOnce, help="Prepared feature cache directory.")
    fit_demo.add_argument("-o", "--output", "--output-dir", dest="output_dir", type=Path,
                          action=StoreOnce, help="Offline Actor and Critic output directory.")
    fit_demo.set_defaults(func=offline_actor_critic, offline_command="train", model=None)


def register_legacy_bc_mc(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(required=True)
    for name, register_options in (
        ("prepare", register_offline_actor_critic_prepare), ("train", register_offline_actor_critic_fit),
    ):
        child = actions.add_parser(name)
        config = child.add_mutually_exclusive_group(required=True)
        config.add_argument("config", type=Path, nargs="?")
        config.add_argument("--runtime", type=Path)
        register_options(child)


def register_launch(parser: argparse.ArgumentParser, *, evaluate: bool = False) -> None:
    parser.add_argument("--generated-dir", type=Path, help="生成的 RLinf Hydra 配置目录。")
    parser.add_argument("--python", help="Python executable used by the generated RLinf command.")
    parser.add_argument("--skip-readiness", action="store_true")
    parser.add_argument("--no-stop-services", action="store_true")
    if evaluate:
        _add_evaluate_engine_args(parser)
    parser.set_defaults(func=launch, evaluate=evaluate)


def register(parser: argparse.ArgumentParser, *, legacy: bool = False):
    actions = parser.add_subparsers(dest="rl_command", required=True)

    replay_check = actions.add_parser("validate-updates", help="Validate production RLT updates and resume without a robot.")
    replay_check.add_argument("config", type=Path)
    replay_check.add_argument("--output", type=Path, required=True)
    replay_check.add_argument("--seeds", default="1234,2345,3456")
    replay_check.add_argument("--rounds", type=int, default=20)
    replay_check.set_defaults(func=validate_updates)

    setup_parser = actions.add_parser("setup", help="同步仓库 .venv 的 RL dependency group。")
    setup_parser.add_argument("--group", choices=("rl", "maniskill"), default="rl")
    setup_parser.set_defaults(func=setup)

    doctor_parser = actions.add_parser("doctor", help="检查 RLinf submodule、环境和 API 兼容性。")
    doctor_parser.set_defaults(func=doctor)

    validate_parser = actions.add_parser("validate", help="验证 RL 算法与环境 backend 配置。")
    validate_parser.add_argument("config", type=Path)
    validate_parser.set_defaults(func=validate)

    workers_parser = actions.add_parser("workers", help="检查环境 backend worker 状态。")
    workers_parser.add_argument("config", type=Path)
    workers_parser.add_argument("--timeout", type=float, default=5.0)
    workers_parser.set_defaults(func=workers)

    for name, evaluate in (("plan", False), ("plan-evaluate", True)):
        plan_parser = actions.add_parser(
            name,
            help=("打印 RL validation 计划；Habitat 默认复用 closed-loop canary。" if evaluate else "打印 RLinf 训练计划。"),
        )
        plan_parser.add_argument("config", type=Path)
        plan_parser.add_argument("--generated-dir", type=Path)
        plan_parser.add_argument("--python", help="Python executable used by the generated RLinf command.")
        if evaluate:
            _add_evaluate_engine_args(plan_parser)
        plan_parser.set_defaults(func=plan, evaluate=evaluate)

    readiness_parser = actions.add_parser("readiness", help="启动/检查环境 backend worker。")
    readiness_parser.add_argument("config", type=Path)
    readiness_parser.add_argument("--service-only", action="store_true")
    readiness_parser.add_argument("--shutdown-after-check", action="store_true")
    readiness_parser.add_argument("--timeout", type=float)
    readiness_parser.add_argument("--service-timeout", type=float)
    readiness_parser.add_argument("--request-timeout", type=float, default=5.0)
    readiness_parser.set_defaults(func=readiness)

    evaluate_parser = actions.add_parser("evaluate", help="评估在线作业中的策略。")
    evaluate_parser.add_argument("config", type=Path)
    register_launch(evaluate_parser, evaluate=True)
    if legacy:
        run_parser = actions.add_parser("run")
        run_parser.add_argument("config", type=Path)
        register_launch(run_parser)
    else:
        register_actor_evaluate(actions.add_parser("evaluate-actor", help="在留出的 episode 上评估离线 Actor。"))

    stop_parser = actions.add_parser("stop-workers", help="停止环境 backend worker，可选停止外部 worker service。")
    stop_parser.add_argument("config", type=Path)
    stop_parser.add_argument("--services", action="store_true")
    stop_parser.set_defaults(func=stop_workers)

    ray_parser = actions.add_parser("ray", help="查看或停止 Enactive RL 使用的本地 Ray 状态。")
    ray_parser.add_argument("--stop", action="store_true")
    ray_parser.set_defaults(func=ray)

    export_parser = actions.add_parser(
        "export",
        help="将 RLinf full actor checkpoint 导出为标准 policy checkpoint。",
    )
    export_parser.add_argument("checkpoint", type=Path)
    export_parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=Path("output/policy-rl-export"),
    )
    export_parser.add_argument(
        "--base-model",
        required=True,
        help="基础 policy checkpoint，用于加载 config 和 processor。",
    )
    export_parser.add_argument(
        "--global-step",
        type=int,
        help=(
            "RL training step. Required when CHECKPOINT has no "
            "global_step_<N> path component."
        ),
    )
    export_parser.set_defaults(func=export_checkpoint)

    farm_supervisor = actions.add_parser(
        "habitat-farm-supervisor",
        help="启动阻塞式 Habitat farm supervisor 服务。",
    )
    farm_supervisor.add_argument("--host", default="0.0.0.0")
    farm_supervisor.add_argument("--port", type=int, default=5899)
    farm_supervisor.add_argument("--project-root", type=Path, default=Path.cwd())
    farm_supervisor.add_argument(
        "--log-dir",
        type=Path,
        default=Path("outputs/rl/habitat_farm/logs"),
    )
    farm_supervisor.add_argument("--python", help="worker service 使用的 Python executable。")
    farm_supervisor.set_defaults(func=habitat_farm_supervisor)

    farm_worker = actions.add_parser(
        "habitat-farm-worker",
        help="启动阻塞式 Habitat farm worker 服务。",
    )
    farm_worker.add_argument("--env-id", default="habitat_worker")
    farm_worker.add_argument("--host", default="0.0.0.0")
    farm_worker.add_argument("--port", type=int, required=True)
    farm_worker.set_defaults(func=habitat_farm_worker)
    return actions.choices


def _add_evaluate_engine_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--engine",
        choices=["auto", "canary", "rlinf"],
        default="auto",
        help="评估引擎；auto 下 Habitat 复用 closed-loop canary，其他 backend 用 RLinf rollout evaluate。",
    )
    parser.add_argument("--out", help="canary 输出目录；默认 training.output_dir/validation_canary/<config>_<stamp>。")
    parser.add_argument("--checkpoint", help="canary checkpoint，默认 validation.canary.checkpoint 或 model.model_path。")
    parser.add_argument("--prompt", help="canary prompt 覆盖，默认依次使用 validation.canary.prompt、model.prompt_path 或所选 checkpoint 内的 recipe。")
    parser.add_argument("--port", type=int, help="canary policy server 端口；默认 9998。")
    parser.add_argument("--gpu", help="canary policy server / Habitat client 使用的 GPU；默认 0。")
    parser.add_argument("--target", type=int, help="canary 目标 episode 数，默认 validation.canary.target、ID 数量或 env.habitat.task_limit。")
    parser.add_argument("--ids", default=None, help="canary 固定 episode id 列表，逗号分隔。")
    parser.add_argument("--habitat-python", help="Habitat client Python；复用 online habitat 的 client hook。")
    parser.add_argument(
        "--save-snapshots",
        action="store_true",
        help="保存 server/Habitat client 的详细调试信息；默认仅保存评测必要产物。",
    )
