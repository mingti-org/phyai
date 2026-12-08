from __future__ import annotations

import argparse
import os
from pathlib import Path

from ..core.errors import CliError
from ..core.paths import python_executable
from ..core.process import run_process


def _python(path: str | Path, *, label: str) -> Path:
    # A venv Python is commonly a symlink to the base interpreter. Keep that
    # path intact so Python can discover the venv's pyvenv.cfg and packages.
    candidate = Path(path).expanduser().absolute()
    if not candidate.is_file():
        raise CliError(f"{label} Python 不存在：{candidate}")
    return candidate


def download(args) -> int:
    return run_process(
        args,
        [
            python_executable(args.repo),
            "-m",
            "tools.psi0.download_weights",
            "--output-dir",
            args.output_dir,
            "--revision",
            args.revision,
        ],
        cwd=args.repo,
    )


def convert(args) -> int:
    cmd = [
        python_executable(args.repo),
        "-m",
        "tools.psi0.convert_checkpoint",
        "--vlm-checkpoint",
        args.vlm_checkpoint,
        "--output-dir",
        args.output_dir,
        "--device",
        args.device,
        "--source-revision",
        args.source_revision,
    ]
    if args.run_dir:
        cmd.extend(["--run-dir", args.run_dir, "--checkpoint-step", args.checkpoint_step])
    else:
        cmd.extend(["--action-checkpoint", args.action_checkpoint])
    if args.report:
        cmd.extend(["--report", args.report])
    if args.skip_value_verification:
        cmd.append("--skip-value-verification")
    return run_process(args, cmd, cwd=args.repo)


def train_lockstep(args) -> int:
    workspace = Path(args.workspace).expanduser().resolve()
    fixture_dir = Path(args.fixture_dir).expanduser().resolve() if args.fixture_dir else workspace / "fixtures"
    reference_output = workspace / "reference"
    enactive_output = workspace / "enactive"
    report = workspace / "lockstep_report.json"
    enactive_python = _python(
        args.enactive_python or python_executable(args.repo),
        label="Enactive",
    )
    reference_root = Path(args.reference_root).expanduser().resolve()
    reference_python = _python(
        args.reference_python or reference_root / ".venv" / "bin" / "python",
        label="Psi0 reference",
    )
    if not args.fixture_dir:
        code = run_process(
            args,
            [
                enactive_python,
                "-m",
                "tools.psi0.make_lockstep_fixture",
                "--output-dir",
                fixture_dir,
                "--num-steps",
                str(args.num_steps),
                "--action-checkpoint",
                args.action_checkpoint,
                "--batch-size",
                str(args.batch_size),
                "--seed",
                str(args.seed),
                "--rtc-max-delay",
                str(args.rtc_max_delay),
            ],
            cwd=args.repo,
        )
        if code:
            return code
    common = [
        "--fixture-dir",
        fixture_dir,
        "--num-steps",
        str(args.num_steps),
        "--device",
        args.device,
        "--snapshot-steps",
        args.snapshot_steps,
    ]
    pythonpath = str(reference_root / "src")
    existing_pythonpath = os.environ.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath = f"{pythonpath}{os.pathsep}{existing_pythonpath}"
    code = run_process(
        args,
        [
            reference_python,
            "-m",
            "tools.psi0.run_reference_lockstep",
            "--action-checkpoint",
            args.action_checkpoint,
            "--output-dir",
            reference_output,
            *common,
        ],
        cwd=args.repo,
        env={"PYTHONPATH": pythonpath},
    )
    if code:
        return code
    code = run_process(
        args,
        [
            enactive_python,
            "-m",
            "tools.psi0.run_enactive_lockstep",
            "--enactive-checkpoint",
            args.enactive_checkpoint,
            "--output-dir",
            enactive_output,
            *common,
        ],
        cwd=args.repo,
    )
    if code:
        return code
    return run_process(
        args,
        [
            enactive_python,
            "-m",
            "tools.psi0.compare_lockstep",
            "--reference-dir",
            reference_output,
            "--enactive-dir",
            enactive_output,
            "--output",
            report,
            "--atol",
            str(args.atol),
            "--rtol",
            str(args.rtol),
        ],
        cwd=args.repo,
    )


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="psi0_command", required=True)

    p_download = sub.add_parser("download", help="下载官方基线 VLM 和 action expert。")
    p_download.add_argument("--output-dir", required=True)
    p_download.add_argument(
        "--revision",
        default="40387265a606adc7f8dd55b289ab400b4b86ab40",
    )
    p_download.set_defaults(func=download)

    p_convert = sub.add_parser("convert", help="逐 tensor 转成 conditioned checkpoint。")
    p_convert.add_argument("--vlm-checkpoint", required=True)
    source = p_convert.add_mutually_exclusive_group(required=True)
    source.add_argument("--action-checkpoint")
    source.add_argument(
        "--run-dir",
        help="官方完整任务 run 目录；导入 task 权重、H/D、图像预处理和 normalization。",
    )
    p_convert.add_argument("--checkpoint-step", default="latest")
    p_convert.add_argument("--output-dir", required=True)
    p_convert.add_argument("--device", default="cpu")
    p_convert.add_argument(
        "--source-revision",
        default="40387265a606adc7f8dd55b289ab400b4b86ab40",
    )
    p_convert.add_argument("--report")
    p_convert.add_argument("--skip-value-verification", action="store_true")
    p_convert.set_defaults(func=convert)

    p_lockstep = sub.add_parser(
        "train-lockstep",
        help="在官方和 Enactive 隔离环境中逐 step 比较 action expert 训练。",
    )
    p_lockstep.add_argument("--action-checkpoint", required=True)
    p_lockstep.add_argument("--enactive-checkpoint", required=True)
    p_lockstep.add_argument("--reference-root", default="../reference/Psi0")
    p_lockstep.add_argument("--reference-python")
    p_lockstep.add_argument("--enactive-python")
    p_lockstep.add_argument("--workspace", default="outputs/analysis/psi0_lockstep")
    p_lockstep.add_argument("--fixture-dir")
    p_lockstep.add_argument("--num-steps", type=int, default=3)
    p_lockstep.add_argument("--batch-size", type=int, default=2)
    p_lockstep.add_argument("--seed", type=int, default=20260825)
    p_lockstep.add_argument(
        "--rtc-max-delay",
        type=int,
        default=0,
        help="官方 exclusive max_delay；0 保持无 prefix 的原始 lockstep。",
    )
    p_lockstep.add_argument("--device", default="cuda")
    p_lockstep.add_argument("--snapshot-steps", default="1,3")
    p_lockstep.add_argument("--atol", type=float, default=0.0)
    p_lockstep.add_argument("--rtol", type=float, default=0.0)
    p_lockstep.set_defaults(func=train_lockstep)
