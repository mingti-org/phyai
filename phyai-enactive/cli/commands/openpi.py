from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ..core.errors import CliError
from ..core.paths import python_executable
from ..core.process import run_process


def convert(args) -> int:
    cmd = [
        python_executable(args.repo),
        "-m",
        "tools.openpi.convert_openpi_pi05_to_policy",
        "--openpi-checkpoint",
        args.openpi_checkpoint,
        "--output-dir",
        args.output_dir,
        "--dtype",
        args.dtype,
        "--max-shard-size",
        args.max_shard_size,
    ]
    if args.action_horizon is not None:
        cmd.extend(["--action-horizon", str(args.action_horizon)])
    if args.discrete_state_input is not None:
        cmd.append("--discrete-state-input" if args.discrete_state_input else "--no-discrete-state-input")
    if args.normalization_json is not None:
        cmd.extend(["--normalization-json", args.normalization_json])
    if args.policy_tokenizer is not None:
        cmd.extend(["--policy-tokenizer", args.policy_tokenizer])
    if args.skip_save:
        cmd.append("--skip-save")
    # Conversion is CPU-only. Hiding CUDA prevents an installed-but-unused
    # DeepSpeed package from probing nvcc while Transformers saves the model.
    return run_process(args, cmd, cwd=args.repo, env={"CUDA_VISIBLE_DEVICES": ""})


def convert_fast(args) -> int:
    cmd = [python_executable(args.repo), "-m", "tools.openpi.convert_openpi_fast_to_policy"]
    for name in (
        "openpi_checkpoint",
        "output_dir",
        "policy_tokenizer",
        "action_dim",
        "action_horizon",
        "processor_path",
        "normalization_json",
        "asset_id",
        "policy_input_json",
        "dtype",
        "max_shard_size",
        "action_token_max_length",
        "max_token_len",
    ):
        value = getattr(args, name)
        if value is not None:
            cmd.extend(["--" + name.replace("_", "-"), str(value)])
    return run_process(
        args,
        cmd,
        cwd=args.repo,
        env={"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"},
    )


OPENPI_OBJECT_ROOTS = {
    "pi0-fast-base": "checkpoints/pi0_fast_base/",
    "pi0-fast-droid": "checkpoints/pi0_fast_droid/",
    "pi05-base": "checkpoints/pi05_base/",
    "pi05-libero": "checkpoints/pi05_libero/",
    "pi05-droid": "checkpoints/pi05_droid/",
}


def download(args) -> int:
    cmd = [
        python_executable(args.repo),
        Path(args.repo) / "tools" / "openpi" / "download_openpi_gcs_checkpoint.py",
        "--object-root",
        OPENPI_OBJECT_ROOTS[args.checkpoint],
        "--output-dir",
        args.output_dir,
        "--workers",
        str(args.workers),
    ]
    if args.force:
        cmd.append("--force")
    return run_process(args, cmd, cwd=args.repo)


def _openpi_python(args) -> Path:
    if args.openpi_python is not None:
        candidate = Path(args.openpi_python).expanduser()
        if candidate.is_file():
            return candidate
        raise CliError(f"OpenPI Python 不存在：{candidate}")
    env_python = os.environ.get("OPENPI_PYTHON")
    if env_python:
        candidate = Path(env_python).expanduser()
        if candidate.is_file():
            return candidate
        raise CliError(f"OPENPI_PYTHON 不存在：{candidate}")
    if args.openpi_root is not None:
        candidate = Path(args.openpi_root).expanduser() / ".venv" / "bin" / "python"
        if candidate.is_file():
            return candidate
        raise CliError(f"OpenPI Python 不存在：{candidate}")
    raise CliError("parity 需要 --openpi-root、--openpi-python 或 OPENPI_PYTHON；不会使用 Enactive 环境代替。")


def _workspace_path(args) -> Path:
    workspace = Path(args.workspace).expanduser()
    if not workspace.is_absolute():
        workspace = Path(args.repo) / workspace
    return workspace.resolve()


def _resolve_action_horizon(args) -> int:
    if args.action_horizon is not None:
        return int(args.action_horizon)
    checkpoint = Path(args.openpi_checkpoint).expanduser()
    checkpoint_dir = checkpoint if checkpoint.is_dir() else checkpoint.parent
    config_path = checkpoint_dir / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("action_horizon") is not None:
            return int(config["action_horizon"])
    return 50


def _run_stage(args, cmd, *, env=None) -> int:
    return run_process(args, cmd, cwd=args.repo, env=env)


def parity(args) -> int:
    workspace = _workspace_path(args)
    if not args.dry_run:
        workspace.mkdir(parents=True, exist_ok=True)
    action_horizon = _resolve_action_horizon(args)
    enactive_python = (
        Path(args.enactive_python).expanduser() if args.enactive_python else Path(python_executable(args.repo))
    )
    if not enactive_python.is_file():
        raise CliError(f"Enactive Python 不存在：{enactive_python}")
    if action_horizon <= 0 or args.num_inference_steps <= 0:
        raise CliError("action_horizon 和 num_inference_steps 必须为正整数。")
    if args.atol < 0 or args.rtol < 0:
        raise CliError("atol 和 rtol 不能为负数。")
    openpi_python = _openpi_python(args)

    if args.input is None:
        model_input = workspace / "model_input.npz"
    else:
        model_input = Path(args.input).expanduser()
        if not model_input.is_absolute():
            model_input = Path(args.repo) / model_input
        model_input = model_input.resolve()
        if not args.dry_run and not model_input.is_file():
            raise CliError(f"prepared model input 不存在：{model_input}")
    openpi_output = workspace / "openpi_actions.npz"
    enactive_output = workspace / "enactive_actions.npz"
    openpi_report = workspace / "openpi_run.json"
    enactive_report = workspace / "enactive_run.json"
    parity_report = Path(args.output_json).expanduser() if args.output_json else workspace / "parity.json"

    if args.input is None:
        fixture_cmd = [
            enactive_python,
            Path(args.repo) / "tools" / "openpi" / "make_pi05_e2e_fixture.py",
            "--output",
            model_input,
            "--action-horizon",
            str(action_horizon),
            "--seed",
            str(args.seed),
        ]
        returncode = _run_stage(args, fixture_cmd, env={"PYTHONPATH": str(args.repo)})
        if returncode != 0:
            return returncode

    openpi_cmd = [
        openpi_python,
        Path(args.repo) / "tools" / "openpi" / "run_openpi_pi05_e2e.py",
        "--openpi-checkpoint",
        args.openpi_checkpoint,
        "--input",
        model_input,
        "--output",
        openpi_output,
        "--report-json",
        openpi_report,
        "--device",
        args.device,
        "--action-horizon",
        str(action_horizon),
        "--num-inference-steps",
        str(args.num_inference_steps),
    ]
    openpi_env = {
        "JAX_PLATFORMS": "cpu",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "PYTHONPATH": "",
    }
    if args.openpi_root is not None:
        openpi_env["PYTHONPATH"] = str(Path(args.openpi_root).expanduser().resolve() / "src")
    returncode = _run_stage(args, openpi_cmd, env=openpi_env)
    if returncode != 0:
        return returncode

    enactive_cmd = [
        enactive_python,
        Path(args.repo) / "tools" / "openpi" / "run_enactive_pi05_e2e.py",
        "--enactive-checkpoint",
        args.enactive_checkpoint,
        "--input",
        model_input,
        "--output",
        enactive_output,
        "--report-json",
        enactive_report,
        "--device",
        args.device,
        "--num-inference-steps",
        str(args.num_inference_steps),
    ]
    returncode = _run_stage(args, enactive_cmd, env={"PYTHONPATH": str(args.repo)})
    if returncode != 0:
        return returncode

    compare_cmd = [
        enactive_python,
        Path(args.repo) / "tools" / "openpi" / "check_openpi_pi05_real_checkpoint_parity.py",
        "--openpi-output",
        openpi_output,
        "--enactive-output",
        enactive_output,
        "--output-json",
        parity_report,
        "--atol",
        str(args.atol),
        "--rtol",
        str(args.rtol),
    ]
    return _run_stage(args, compare_cmd, env={"PYTHONPATH": str(args.repo)})


def train_lockstep(args) -> int:
    enactive_python = args.enactive_python or python_executable(args.repo)
    cmd = [
        python_executable(args.repo),
        Path(args.repo) / "tools" / "openpi" / "run_openpi_pi05_lockstep.py",
        "--openpi-root",
        args.openpi_root,
        "--openpi-python",
        args.openpi_python,
        "--enactive-python",
        str(enactive_python),
        "--enactive-checkpoint",
        args.enactive_checkpoint,
        "--runtime-config",
        args.runtime_config,
        "--base-params",
        args.base_params,
        "--assets-dir",
        args.assets_dir,
        "--accelerate-config",
        args.accelerate_config,
        "--workspace",
        args.workspace,
        "--num-steps",
        str(args.num_steps),
        "--global-batch-size",
        str(args.global_batch_size),
        "--image-batch-size",
        str(getattr(args, "image_batch_size", 64)),
        "--milestones",
        *(str(value) for value in args.milestones),
        "--official-gpus",
        args.official_gpus,
        "--enactive-gpus",
        args.enactive_gpus,
        "--num-workers",
        str(args.num_workers),
        "--execution-mode",
        args.execution_mode,
    ]
    if args.expected_operators is not None:
        cmd.extend(("--expected-operators", json.dumps(args.expected_operators, sort_keys=True, separators=(",", ":"))))
    if args.exchange_dir is not None:
        cmd.extend(("--exchange-dir", str(args.exchange_dir)))
    return run_process(args, cmd, cwd=args.repo, env={"PYTHONPATH": str(args.repo)})


def libero_eval(args) -> int:
    cmd = [
        python_executable(args.repo),
        Path(args.repo) / "scripts" / "entrypoints" / "eval" / "openpi_libero_suite.py",
        "--checkpoint",
        args.checkpoint,
        "--openpi-root",
        args.openpi_root,
        "--libero-python",
        args.libero_python,
        "--output",
        args.output,
        "--num-trials-per-task",
        str(args.num_trials_per_task),
        "--seed",
        str(args.seed),
        "--policy-seed",
        str(args.policy_seed),
        "--replan-steps",
        str(args.replan_steps),
        "--port",
        str(args.port),
        "--gpu",
        str(args.gpu),
        "--num-inference-steps",
        str(args.num_inference_steps),
    ]
    if args.inference_runtime:
        cmd.extend(("--inference-runtime", args.inference_runtime))
    if args.compute_precision is not None:
        cmd.extend(("--compute-precision", args.compute_precision))
    if args.suites:
        cmd.extend(["--suites", *args.suites])
    if args.allow_unfinished_checkpoint:
        cmd.append("--allow-unfinished-checkpoint")
    return run_process(args, cmd, cwd=args.repo)


def libero_paired_eval(args) -> int:
    cmd = [
        python_executable(args.repo),
        Path(args.repo) / "scripts" / "entrypoints" / "eval" / "openpi_libero_paired_eval.py",
        "--enactive-checkpoint",
        args.enactive_checkpoint,
        "--official-checkpoint",
        args.official_checkpoint,
        "--openpi-root",
        args.openpi_root,
        "--openpi-python",
        args.openpi_python,
        "--libero-python",
        args.libero_python,
        "--output",
        args.output,
        "--port",
        str(args.port),
        "--average-tolerance-pp",
        str(args.average_tolerance_pp),
        "--suite-tolerance-pp",
        str(args.suite_tolerance_pp),
    ]
    if args.gpus:
        cmd.extend(("--gpus", *(str(gpu) for gpu in args.gpus)))
    else:
        cmd.extend(("--gpu", str(args.gpu)))
    if args.inference_runtime:
        cmd.extend(("--inference-runtime", args.inference_runtime))
    if args.compute_precision is not None:
        cmd.extend(("--compute-precision", args.compute_precision))
    if args.force:
        cmd.append("--force")
    return run_process(args, cmd, cwd=args.repo)


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="openpi_command", required=True)

    p_convert = sub.add_parser("convert", help="把 OpenPI pi0.5 PyTorch checkpoint 转成 LayerwiseModel。")
    p_convert.add_argument("--openpi-checkpoint", required=True)
    p_convert.add_argument("--output-dir", required=True)
    p_convert.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p_convert.add_argument(
        "--action-horizon",
        type=int,
        default=None,
        help="默认读取 OpenPI checkpoint config.json；pi05-libero 为 10。",
    )
    p_convert.add_argument("--max-shard-size", default="5GB")
    p_convert.add_argument("--normalization-json")
    p_convert.add_argument("--policy-tokenizer")
    p_convert.add_argument(
        "--discrete-state-input",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="pi05_libero 使用 --no-discrete-state-input；默认读取源 config，缺失时为 true。",
    )
    p_convert.add_argument("--skip-save", action="store_true")
    p_convert.set_defaults(func=convert)

    p_fast = sub.add_parser("convert-fast", help="把官方 π₀-FAST Orbax checkpoint 转成 UnderstanderModel。")
    p_fast.add_argument("--openpi-checkpoint", required=True, help="本地官方 checkpoint 根目录或 Orbax params 目录。")
    p_fast.add_argument("--output-dir", required=True)
    p_fast.add_argument("--policy-tokenizer", required=True, help="官方 PaliGemma SentencePiece tokenizer.model。")
    p_fast.add_argument("--action-dim", type=int, required=True, help="源策略的动作维度；不从权重或机器人名称猜测。")
    p_fast.add_argument("--action-horizon", type=int, required=True, help="源策略的完整动作块长度。")
    p_fast.add_argument("--processor-path", help="可选 PaliGemma processor 资产目录。")
    stats = p_fast.add_mutually_exclusive_group()
    stats.add_argument("--normalization-json", help="显式的真实 state/action 归一化统计 JSON。")
    stats.add_argument("--asset-id", help="显式选择源 checkpoint assets/<asset-id>/norm_stats.json。")
    p_fast.add_argument("--policy-input-json", help="相机、state/action 维度与预处理合同；与归一化统计成对提供。")
    p_fast.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    p_fast.add_argument("--max-shard-size", default="5GB")
    p_fast.add_argument("--action-token-max-length", type=int, default=256, help="生成动作后缀的 Token 预算。")
    p_fast.add_argument(
        "--max-token-len",
        type=int,
        default=250,
        help="非图像前缀文本上限，默认 250；不截断动作后缀，后缀由 --action-token-max-length 限制。",
    )
    p_fast.set_defaults(func=convert_fast)

    p_download = sub.add_parser("download", help="从 OpenPI 官方公开 GCS 下载固定 checkpoint tree。")
    p_download.add_argument("checkpoint", choices=sorted(OPENPI_OBJECT_ROOTS))
    p_download.add_argument("--output-dir", required=True)
    p_download.add_argument("--workers", type=int, default=4)
    p_download.add_argument("--force", action="store_true")
    p_download.set_defaults(func=download)

    p_parity = sub.add_parser("parity", help="在独立环境中比较 OpenPI 与 LayerwiseModel 的最终 action。")
    p_parity.add_argument("--openpi-checkpoint", required=True)
    p_parity.add_argument("--enactive-checkpoint", required=True)
    p_parity.add_argument(
        "--openpi-root", type=Path, help="OpenPI checkout；仅 reference runner 使用其 .venv 和 src/。"
    )
    p_parity.add_argument(
        "--openpi-python",
        type=Path,
        help="显式指定只能运行 OpenPI reference 的 Python；也可设置 OPENPI_PYTHON。",
    )
    p_parity.add_argument("--enactive-python", type=Path, help="Enactive runner Python；默认使用根目录 .venv。")
    p_parity.add_argument("--workspace", type=Path, default=Path("outputs/openpi/parity"))
    p_parity.add_argument(
        "--input",
        type=Path,
        help="已准备的 model-input NPZ；提供后跳过随机 fixture，适合真实图像/token parity。",
    )
    p_parity.add_argument("--action-horizon", type=int, default=None, help="默认从 checkpoint config 读取。")
    p_parity.add_argument("--seed", type=int, default=20260520)
    p_parity.add_argument("--device", default="cuda")
    p_parity.add_argument("--num-inference-steps", type=int, default=10)
    p_parity.add_argument("--atol", type=float, default=1e-5, help="float32 parity 绝对容差；传 0 检查 bitwise。")
    p_parity.add_argument("--rtol", type=float, default=1e-5, help="float32 parity 相对容差；传 0 检查 bitwise。")
    p_parity.add_argument("--output-json", type=Path)
    p_parity.set_defaults(func=parity)

    p_train_lockstep = sub.add_parser(
        "train-lockstep",
        help="用官方 JAX 4 卡与 Enactive FSDP 4 卡执行逐步训练数值对齐。",
    )
    p_train_lockstep.add_argument("--enactive-checkpoint", required=True)
    p_train_lockstep.add_argument(
        "--runtime-config",
        default="scripts/configs/runtime/vla__openpi_pi05_libero.yaml",
        help="Training runtime containing compute/parameter precision and optimizer/batch contract.",
    )
    p_train_lockstep.add_argument("--openpi-root", default="../reference/openpi")
    p_train_lockstep.add_argument("--openpi-python", default=".openpi-official-venv/bin/python")
    p_train_lockstep.add_argument("--enactive-python", type=Path)
    p_train_lockstep.add_argument("--base-params", default="../reference/openpi/ckpts/openpi/pi05_base/params")
    p_train_lockstep.add_argument("--assets-dir", default="../reference/openpi/ckpts/openpi/pi05_libero/assets")
    p_train_lockstep.add_argument(
        "--accelerate-config",
        default="scripts/configs/runtime/accelerate/fsdp_full_shard_g4_limit_all_gathers.yaml",
    )
    p_train_lockstep.add_argument("--workspace", default="outputs/analysis/openpi_pi05_lockstep_100")
    p_train_lockstep.add_argument(
        "--exchange-dir",
        help="Optional local directory for ephemeral per-step fixtures; use /tmp to avoid shared-storage I/O",
    )
    p_train_lockstep.add_argument("--num-steps", type=int, default=100)
    p_train_lockstep.add_argument(
        "--global-batch-size",
        type=int,
        default=256,
        help=(
            "Shared global batch for both runners. The official reproduction contract is 256; "
            "smaller values are diagnostic and must be divisible by four."
        ),
    )
    p_train_lockstep.add_argument(
        "--image-batch-size",
        type=int,
        default=64,
        help="每个 Enactive rank 的 SigLIP 图像 chunk；避免继承旧 checkpoint 的逐图值。",
    )
    p_train_lockstep.add_argument("--milestones", type=int, nargs="+", default=(1, 10, 100))
    p_train_lockstep.add_argument("--official-gpus", default="0,1,2,3")
    p_train_lockstep.add_argument("--enactive-gpus", default="4,5,6,7")
    p_train_lockstep.add_argument("--num-workers", type=int, default=2)
    p_train_lockstep.add_argument(
        "--expected-operators",
        type=json.loads,
        help='校验 checkpoint 的完整算子映射，每项均为 {"numerics", "backend"}。默认使用 OpenPI SDPA 基准。',
    )
    p_train_lockstep.add_argument(
        "--execution-mode",
        choices=("sequential", "concurrent"),
        default="sequential",
        help="Run the official fixture producer before Enactive (default) or keep both resident concurrently",
    )
    p_train_lockstep.set_defaults(func=train_lockstep)

    p_libero = sub.add_parser(
        "eval-libero",
        help="用官方 OpenPI runner 评测 layerwise action-flow Pi0.5 checkpoint 并保存视频。",
    )
    p_libero.add_argument("checkpoint")
    p_libero.add_argument("--openpi-root", default="../reference/openpi")
    p_libero.add_argument("--libero-python", default=".libero-eval-venv/bin/python")
    p_libero.add_argument("--output", required=True)
    p_libero.add_argument(
        "--suites",
        nargs="+",
        choices=("libero_spatial", "libero_object", "libero_goal", "libero_10"),
    )
    p_libero.add_argument("--num-trials-per-task", type=int, default=50)
    p_libero.add_argument("--seed", type=int, default=7)
    p_libero.add_argument("--policy-seed", type=int, default=0)
    p_libero.add_argument("--replan-steps", type=int, default=5)
    p_libero.add_argument("--port", type=int, default=8011)
    p_libero.add_argument("--gpu", type=int, default=0)
    p_libero.add_argument(
        "--inference-runtime",
        help="可选的部署配置 YAML。",
    )
    p_libero.add_argument("--compute-precision", choices=("fp32", "bf16", "fp16"))
    p_libero.add_argument("--num-inference-steps", type=int, default=10)
    p_libero.add_argument("--allow-unfinished-checkpoint", action="store_true")
    p_libero.set_defaults(func=libero_eval)

    p_paired = sub.add_parser(
        "eval-libero-paired",
        help="同一官方 runner/episodes 下配对评测官方与 layerwise action-flow Pi0.5。",
    )
    p_paired.add_argument("--enactive-checkpoint", required=True)
    p_paired.add_argument("--official-checkpoint", required=True)
    p_paired.add_argument("--openpi-root", default="../reference/openpi")
    p_paired.add_argument("--openpi-python", default=".openpi-official-venv/bin/python")
    p_paired.add_argument("--libero-python", default=".libero-eval-venv/bin/python")
    p_paired.add_argument("--output", required=True)
    p_paired.add_argument("--gpu", type=int, default=0)
    p_paired.add_argument(
        "--gpus",
        nargs="+",
        type=int,
        help="将四个 suite 并行分配到显式 GPU 列表；未设置时使用 --gpu 单卡。",
    )
    p_paired.add_argument("--port", type=int, default=8011)
    p_paired.add_argument(
        "--inference-runtime",
        help="可选的部署配置 YAML。",
    )
    p_paired.add_argument("--compute-precision", choices=("fp32", "bf16", "fp16"))
    p_paired.add_argument("--average-tolerance-pp", type=float, default=2.0)
    p_paired.add_argument("--suite-tolerance-pp", type=float, default=4.0)
    p_paired.add_argument("--force", action="store_true")
    p_paired.set_defaults(func=libero_paired_eval)
