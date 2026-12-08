from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .commands import register_commands
from .core.errors import CliError
from .core.output import json_default
from .core.paths import find_repo_root


GLOBAL_FLAGS = {"--dry-run", "--print-cmd", "--json", "--verbose", "--quiet"}
GLOBAL_VALUE_OPTIONS = {"--repo", "--env-file", "--env"}
CLI_EPILOG = """常用路径:
  1. 环境/配置检查: enactive doctor --train-default && enactive config inspect --model default --data default --runtime default
  2. GPU 推荐:      enactive gpu --model default --profile safe
  3. 训练:          enactive train --init <checkpoint> --gpu-profile safe --dry-run --print-cmd
  4. open-loop:     enactive eval data <checkpoint> --batch --gpus 8 --samples 200
  5. 闭环/真机:     enactive online habitat <checkpoint> ... 或 enactive online server/client ...
  6. UE benchmark:  enactive benchmark run --simulator ue --config configs/benchmark/runs/enactive_pointnav.yaml

入口分层:
  主线: doctor / config / model / gpu / train / eval / online / benchmark
  资产: data / ckpt / metadata
  专项: dagger / tokenizer / distributed / profile / openpi / psi0
  高级工具: tool
"""


def _normalize_global_args(argv: list[str]) -> list[str]:
    """允许全局参数写在子命令后面，例如 `enactive train --dry-run`。"""
    global_args: list[str] = []
    rest: list[str] = []
    idx = 0
    while idx < len(argv):
        token = argv[idx]
        if token == "--":
            rest.extend(argv[idx:])
            break
        if token in GLOBAL_FLAGS:
            global_args.append(token)
            idx += 1
            continue
        matched_value_opt = None
        for opt in GLOBAL_VALUE_OPTIONS:
            if token == opt or token.startswith(opt + "="):
                matched_value_opt = opt
                break
        if matched_value_opt is not None:
            global_args.append(token)
            if token == matched_value_opt:
                if idx + 1 >= len(argv):
                    rest.append(token)
                    idx += 1
                    continue
                global_args.append(argv[idx + 1])
                idx += 2
            else:
                idx += 1
            continue
        rest.append(token)
        idx += 1
    return [*global_args, *rest]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="enactive",
        description="Enactive 项目的统一开发/训练/评测 CLI。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=CLI_EPILOG,
    )
    _add_global_args(parser)

    register_commands(parser)
    return parser


def _add_global_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo", type=Path, help="项目根目录；默认从当前目录向上查找。")
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的命令，不真正运行。")
    parser.add_argument("--print-cmd", action="store_true", help="运行前打印展开后的命令和关键环境变量。")
    parser.add_argument("--json", action="store_true", help="尽可能以 JSON 输出 CLI 自身结果。")
    parser.add_argument("--verbose", action="store_true", help="输出更多诊断信息。")
    parser.add_argument("--quiet", action="store_true", help="减少非必要输出。")
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="给子进程追加环境变量，可重复传入。",
    )
    parser.add_argument("--env-file", type=Path, help="读取 .env 风格的环境变量文件。")


def run(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    outer_argv = raw_argv[: raw_argv.index("--")] if "--" in raw_argv else raw_argv
    argv = _normalize_global_args(raw_argv)
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        for flag in GLOBAL_FLAGS.intersection(outer_argv):
            setattr(args, flag[2:].replace("-", "_"), True)
        args.repo = find_repo_root(args.repo or Path.cwd())
        return int(args.func(args) or 0)
    except CliError as exc:
        if "--json" in outer_argv:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": str(exc),
                        "code": exc.exit_code,
                        "payload": exc.payload,
                    },
                    ensure_ascii=False,
                    indent=2,
                    default=json_default,
                )
            )
        else:
            print(f"enactive: error: {exc}", file=sys.stderr)
        return int(exc.exit_code)
    except KeyboardInterrupt:
        print("enactive: interrupted", file=sys.stderr)
        return 130
