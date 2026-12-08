from __future__ import annotations

import argparse
import importlib


COMMANDS = {
    "doctor": "检查项目环境和常见 sidecar。",
    "config": "查看/解析 preset 和 YAML 配置。",
    "model": "枚举、解释、组合和创建模型组件。",
    "gpu": "检测本机 GPU 并为 model preset 推荐 accelerate 配置。",
    "train": "按配置启动训练、准备特征和管理在线作业。",
    "eval": "离线/open-loop 与外部基线评测；Enactive 在线闭环请用 enactive online。",
    "online": "在线闭环/部署正门：托管评测、policy server、真实世界/仿真 client。",
    "benchmark": "Run a closed-loop benchmark through a simulator client.",
    "data": "数据配置检查和数据工具入口。",
    "ckpt": "checkpoint 检查工具。",
    "metadata": "VLA metadata sidecar 工具。",
    "dagger": "DAgger post-SFT stage 工具。",
    "tokenizer": "动作 tokenizer 工具。",
    "distributed": "多机/多卡训练规划和环境检查。",
    "profile": "性能分析工具入口。",
    "openpi": "OpenPI 权重转换/检查入口。",
    "psi0": "Psi0 官方权重导入和隔离 parity 工具。",
    "tool": "高级：列出或运行 tools/ 下的人工分析工具。",
}


class _LazyCommands(argparse._SubParsersAction):
    """Build the selected parser with the already parsed repository context."""

    def __call__(self, parser, namespace, values, option_string=None):
        name, *argv = values
        command = "train" if name == "rl" else name
        module = importlib.import_module(f"{__name__}.{command}")
        entry = argparse.ArgumentParser(prog=self.choices[command].prog, allow_abbrev=command != "train")
        if command == "train":
            parsed, extras = module.parse_known_args(entry, argv, repo=namespace.repo, legacy_rl=name == "rl")
        else:
            module.register(entry)
            parsed, extras = entry.parse_known_args(argv)
        vars(namespace).update(vars(parsed), command=command)
        if extras:
            vars(namespace).setdefault(argparse._UNRECOGNIZED_ARGS_ATTR, []).extend(extras)


def register_commands(parser: argparse.ArgumentParser) -> None:
    subparsers = parser.add_subparsers(
        dest="command", metavar="<command>", required=True, action=_LazyCommands,
    )
    for name, help_text in COMMANDS.items():
        subparsers.add_parser(name, help=help_text)
    subparsers.add_parser("rl")
