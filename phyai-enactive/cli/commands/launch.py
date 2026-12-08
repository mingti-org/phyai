from __future__ import annotations

import argparse
from pathlib import Path

from enactive.runtime.inference.manipulation.high_policy.registry import (
    registered_manipulation_high_policy_modes,
)
from enactive.runtime.inference.navigation.high_policy.registry import registered_high_policy_modes

from ..core.errors import CliError
from ..core.paths import python_executable
from ..core.process import run_process


def registered_server_high_policy_modes() -> tuple[str, ...]:
    return tuple(sorted({*registered_high_policy_modes(), *registered_manipulation_high_policy_modes()}))


def resolve_server_high_policy_env(
    checkpoint: str,
    requested_mode: str | None,
    *,
    high_policy_config: str | Path | None = None,
    repo: str | Path | None = None,
) -> dict[str, str]:
    from enactive.core.checkpoint.policy_contract import (
        ONLINE_POLICY_CONTRACT_MANIPULATION,
        ONLINE_POLICY_CONTRACT_NAVIGATION,
    )
    from enactive.modeling.models.common.registry import checkpoint_online_policy_contract

    checkpoint_path = Path(checkpoint).expanduser()
    if not checkpoint_path.is_absolute() and repo is not None:
        checkpoint_path = Path(repo) / checkpoint_path
    try:
        contract = checkpoint_online_policy_contract(str(checkpoint_path))
    except (OSError, ValueError) as exc:
        raise CliError(f"无法读取 checkpoint 的在线策略合同（{checkpoint_path}）\n{exc}") from exc
    modes_by_contract = {
        ONLINE_POLICY_CONTRACT_NAVIGATION: set(registered_high_policy_modes()),
        ONLINE_POLICY_CONTRACT_MANIPULATION: set(registered_manipulation_high_policy_modes()),
    }
    available = modes_by_contract.get(contract)
    if available is None:
        raise CliError(f"checkpoint 声明了不支持的 online policy contract: {contract!r}")
    config_path: Path | None = None
    if high_policy_config:
        config_path = Path(high_policy_config).expanduser()
        if not config_path.is_absolute() and repo is not None:
            config_path = Path(repo) / config_path
        config_path = config_path.resolve()
        try:
            if contract == ONLINE_POLICY_CONTRACT_NAVIGATION:
                from enactive.runtime.inference.navigation.high_policy.config import HighPolicyConfig

                resolved_config = HighPolicyConfig.from_yaml(
                    config_path,
                    provider_override=requested_mode,
                )
            else:
                from enactive.runtime.inference.manipulation.high_policy.config import (
                    ManipulationHighPolicyConfig,
                )

                resolved_config = ManipulationHighPolicyConfig.from_yaml(
                    config_path,
                    provider_override=requested_mode,
                )
        except (FileNotFoundError, ValueError) as exc:
            raise CliError(f"{contract} High Policy 配置无效: {exc}") from exc
        mode = resolved_config.mode
    else:
        mode = str(requested_mode or "off").strip().lower() or "off"
    if mode != "off" and mode not in available:
        choices = ", ".join(("off", *sorted(available)))
        raise CliError(f"--high-policy {mode!r} 不适用于 {contract} checkpoint；可选值：{choices}")
    return {
        "ENACTIVE_SIM_HIGH_POLICY": mode if contract == ONLINE_POLICY_CONTRACT_NAVIGATION else "off",
        "ENACTIVE_MANIPULATION_HIGH_POLICY": (mode if contract == ONLINE_POLICY_CONTRACT_MANIPULATION else "off"),
        "ENACTIVE_SIM_HIGH_POLICY_CONFIG": (
            str(config_path) if config_path and contract == ONLINE_POLICY_CONTRACT_NAVIGATION else ""
        ),
        "ENACTIVE_MANIPULATION_HIGH_POLICY_CONFIG": (
            str(config_path) if config_path and contract == ONLINE_POLICY_CONTRACT_MANIPULATION else ""
        ),
    }


def add_server_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--inference-runtime", help="部署配置 YAML，选择服务的计算精度和编译模式。")
    parser.add_argument("--compute-precision", choices=("fp32", "bf16", "fp16"), help="覆盖服务的计算精度。")
    parser.add_argument("--compile-mode", choices=("none", "default", "reduce-overhead"), help="覆盖服务的编译模式。")


def resolve_online_server_env(args) -> dict[str, str]:
    env = resolve_server_high_policy_env(
        args.checkpoint, args.high_policy, high_policy_config=args.high_policy_config, repo=args.repo,
    )
    preset = getattr(args, "inference_runtime", None)
    compute = getattr(args, "compute_precision", None)
    compile_mode = getattr(args, "compile_mode", None)
    if preset:
        env["ENACTIVE_SIM_INFERENCE_RUNTIME"] = str((Path(args.repo) / Path(preset).expanduser()).resolve())
    if compute is not None:
        env["ENACTIVE_SIM_COMPUTE_PRECISION"] = compute
    if compile_mode is not None:
        env["ENACTIVE_SIM_COMPILE_MODE"] = compile_mode
    return env


def launch_server(args) -> int:
    env: dict[str, object | None] = {
        "ENACTIVE_SIM_MODEL_PATH": args.checkpoint,
        "ENACTIVE_SIM_NORMALIZATION_TASK": getattr(args, "normalization_task", None),
        "ENACTIVE_SIM_NORMALIZATION_PATH": getattr(args, "normalization_path", None),
        "ENACTIVE_SIM_PORT": args.port,
        "ENACTIVE_SIM_METADATA_PATH": args.metadata,
        "ENACTIVE_SIM_PROMPT_PATH": args.prompt,
        "ENACTIVE_SIM_DEBUG_DIR": args.debug_dir,
        "ENACTIVE_SIM_CONTEXT_MIX": args.context_mix,
        "ENACTIVE_SIM_STOP_MODE": args.stop_mode,
        "ENACTIVE_SIM_SAVE_SNAPSHOTS": "1" if args.save_snapshots else "0",
        "ENACTIVE_SIM_NUM_INFERENCE_STEPS": getattr(args, "num_inference_steps", None),
        "ENACTIVE_SIM_ACTION_NOISE_MODE": getattr(args, "action_noise_mode", None),
        "ENACTIVE_SIM_ACTION_NOISE_SEED": getattr(args, "action_noise_seed", None),
        "ENACTIVE_SIM_ACTION_NOISE_NAMESPACE": getattr(args, "action_noise_namespace", None),
        "ENACTIVE_SIM_ACTION_NOISE_STD": getattr(args, "action_noise_std", None),
        "ENACTIVE_SIM_ACTION_STATE_SOURCE": getattr(args, "action_state_source", None),
        "CUDA_VISIBLE_DEVICES": args.cuda,
        "ENACTIVE_DAGGER_COLLECT": "1" if args.dagger else None,
        "ENACTIVE_DAGGER_DIR": args.dagger_dir,
        **resolve_online_server_env(args),
    }
    cmd = [python_executable(args.repo), "-m", "enactive.runtime.inference.server"]
    return run_process(args, cmd, env=env, cwd=args.repo)


def add_normalization_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--normalization-task", choices=("vln", "tracking", "objectnav"), help="可选统计任务覆盖；默认按真实任务或唯一已有项选择。")
    parser.add_argument("--normalization-path", help="可选新格式统计文件；默认读取被测 checkpoint。")


def add_server_args(parser: argparse.ArgumentParser) -> None:
    add_normalization_args(parser)
    parser.add_argument("checkpoint", help="模型 checkpoint 或模型目录。")
    parser.add_argument("--port", type=int, default=9998, help="服务端口，默认 9998。")
    parser.add_argument("--metadata", help="显式 vla_metadata.json；不传则从 checkpoint/父目录自动查找。")
    parser.add_argument("--prompt", help="显式 prompt python 文件；不传则从 checkpoint 配置自动查找。")
    parser.add_argument("--debug-dir", default="./output/enactive_sim_debug", help="服务端调试输出目录。")
    parser.add_argument("--context-mix", help="覆盖 ENACTIVE_SIM_CONTEXT_MIX，例如 none=1.0。")
    parser.add_argument("--stop-mode", choices=["raw", "guarded", "no_early_stop"], help="覆盖服务端 stop gate 模式。")
    parser.add_argument(
        "--save-snapshots",
        action="store_true",
        help="保存 policy decision 调试快照；默认关闭。",
    )
    parser.add_argument(
        "--inference-steps",
        "--num-inference-steps",
        dest="num_inference_steps",
        type=int,
        help="Flow Matching denoise 步数；不传时由 checkpoint 对应的 policy handler 决定。",
    )
    parser.add_argument("--cuda", help="写入 CUDA_VISIBLE_DEVICES。")
    add_server_runtime_args(parser)
    parser.add_argument("--dagger", action="store_true", help="开启 DAgger 采集。")
    parser.add_argument("--dagger-dir", help="DAgger 样本输出目录。")
    parser.add_argument(
        "--action-noise-mode",
        choices=["auto", "stable", "random"],
        help="DiT initial noise: auto fixes supported generators; stable requires support; random keeps legacy sampling.",
    )
    parser.add_argument("--action-noise-seed", type=int, help="Base seed for request-stable DiT noise.")
    parser.add_argument(
        "--action-noise-namespace",
        help=(
            "Stable-noise comparison namespace; defaults to a checkpoint-path-independent shared value. "
            "Use the same value for paired model comparisons."
        ),
    )
    parser.add_argument("--action-noise-std", type=float, help="Positive Gaussian std for stable DiT noise.")
    parser.add_argument(
        "--action-state-source",
        choices=["episode_relative", "adapter_state", "zero"],
        help="Diagnostic source for action_input.state; default keeps episode_relative.",
    )
    parser.add_argument(
        "--high-policy",
        choices=("off", *registered_server_high_policy_modes()),
        help=(
            "可选的 High Policy provider 覆盖；常规由 --high-policy-config 的 provider 选择，"
            "有配置时只允许同名确认或 off。"
        ),
    )
    parser.add_argument(
        "--high-policy-config",
        help=(
            "High Policy YAML；顶层 provider 选择实现，其余字段由 checkpoint contract 对应的 "
            "navigation/manipulation owner 解析。"
        ),
    )
