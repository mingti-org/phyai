# 新增 CLI 命令

`enactive` 是训练、评估、在线服务和数据工具的统一入口。新增用户工作流时优先扩展已有命令组；只有形成独立、稳定的用户概念时才新增顶层命令。CLI 负责解析参数、解析配置、展示计划和启动进程，不拥有模型、数据或 simulator 业务逻辑。

## 选择命令层级

| 需求 | 放置方式 |
|---|---|
| 训练的新选项 | 扩展 `enactive train` 和 runtime YAML |
| 数据检查工具 | 扩展 `enactive data` |
| checkpoint 操作 | 扩展 `enactive ckpt` |
| 在线 server/client 能力 | 扩展 `enactive online` |
| 独立且会长期维护的工作流 | 新增 `cli/commands/<name>.py` |
| 一次性研究分析 | 放 `tools/`，不要进入主 CLI |

不要新增 shell-only 正门。`scripts/entrypoints/` 可以是 CLI 启动的底层 Python 入口，但参数、错误和 dry-run 语义由 CLI 统一提供。

## 新命令组示例

新增 `cli/commands/audit.py`：

```python
from __future__ import annotations

import argparse

from cli.core.errors import CliError


def run_audit(args) -> int:
    report = build_audit_report(args.repo, config=args.config)
    if not report.ok:
        raise CliError(report.summary)
    print(report.summary)
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("audit", help="检查一个实验产物。")
    parser.add_argument("config", help="实验配置路径。")
    parser.set_defaults(func=run_audit)
```

然后只在 `cli/commands/__init__.py` 的 `COMMAND_MODULES` 注册一次：

```python
COMMAND_MODULES = (
    ...,
    "audit",
)
```

命令实现应把可测试的业务函数放回对应 `enactive/` 子系统；CLI 文件只做参数到 API 的适配。

## 启动子进程

需要运行训练或服务进程时，复用：

- `cli.core.paths.python_executable()` 选择仓库环境。
- `cli.core.process.run_process()` 统一 `--dry-run`、`--print-cmd`、环境变量和退出码。
- `cli.core.errors.CliError` 返回用户可理解的错误。
- `args.repo` 使用全局解析后的仓库根目录，不自行猜测工作目录。

```python
from cli.core.paths import python_executable
from cli.core.process import run_process


def launch(args) -> int:
    cmd = [python_executable(args.repo), "-m", "enactive.some_runtime"]
    return run_process(
        args,
        cmd,
        env={"ENACTIVE_CONFIG": args.config},
        cwd=args.repo,
    )
```

不要用 `os.system()`、拼接未转义 shell 字符串，或另写一套 GPU/环境解析。

## 配置驱动

一组会随实验变化的参数应进入对应 YAML，而不是继续扩展几十个 CLI flags。CLI 参数适合：

- 选择配置文件或 checkpoint。
- 端口、设备、输出目录等本次启动覆盖。
- `--dry-run`、`--json`、`--verbose` 等交互方式。

密钥不得作为默认值写进代码或 YAML。模型、数据、runtime 和 High Policy 配置都应调用现有解析器，不能在 CLI 中再次 `yaml.safe_load()` 后手工解释字段。

## 帮助与兼容性

- help 使用中文，包含单位和默认行为。
- 稳定参数改名时保留有明确期限的 alias，并在文档中迁移；不要永久维护两条执行路径。
- choices 从 registry 导出，例如 simulator client 使用 `SIMULATOR_CLIENTS`，不能再复制字符串 tuple。
- `--json` 输出必须可序列化且字段稳定；普通文本优先给出下一步动作。
- lightweight 命令若需要避免导入 torch，在 `cli/app.py` 的轻量加载策略中显式评估，而不是到处延迟 import。

## 测试清单

1. parser 默认值、必需参数、alias 和非法 choices。
2. `--dry-run --print-cmd` 不产生外部副作用，且展开命令正确。
3. 子进程非零退出码和配置错误变成 `CliError`。
4. 从仓库根目录和子目录调用时路径解析一致。
5. registry 新增项自动出现在 choices 中。
6. `python -m cli --help` 和目标子命令 `--help` 可运行。

```bash
.venv/bin/python -m cli --help
.venv/bin/python -m cli audit --help
.venv/bin/python -m pytest -q tools/ci/test_golden_path_cli.py
```

新增稳定命令后同步[CLI 参考](../cli.md)、`cli/README.md`、[代码地图](./code_map.md)、`enactive-cli` Skill 和 wheel 必备文件检查。
