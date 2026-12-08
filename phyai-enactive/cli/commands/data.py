from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from ..core.config import data_config_display_kind, load_yaml
from ..core.output import emit, table
from ..core.paths import python_executable
from ..core.presets import PresetResolver
from ..core.process import run_process
from ..core.validation import checks_payload, data_config_checks, format_checks
from enactive.data.vla import resolve_valid_action_dim_from_config


def _data_summary(path: Path) -> dict[str, Any]:
    cfg = load_yaml(path)
    datasets = cfg.get("datasets") or []
    adapters = Counter()
    for item in datasets:
        if not isinstance(item, dict):
            continue
        adapters[str(item.get("adapter") or "<unknown>")] += 1
    return {
        "path": path,
        "data_kind": data_config_display_kind(datasets),
        "trajectory_representation": cfg.get("trajectory_representation", "step_delta"),
        "action_horizon": cfg.get("action_horizon"),
        "valid_action_dim": resolve_valid_action_dim_from_config(cfg),
        "source_count": len(datasets),
        "adapters": dict(adapters.most_common()),
    }


def inspect_data(args) -> int:
    path = PresetResolver(args.repo).resolve("data", args.config).path
    summary = _data_summary(path)
    lines = [
        table(
            ("key", "value"),
            [
                ("path", summary["path"]),
                ("data_kind", summary["data_kind"]),
                ("trajectory_representation", summary["trajectory_representation"]),
                ("action_horizon", summary["action_horizon"]),
                ("valid_action_dim", summary["valid_action_dim"]),
                ("source_count", summary["source_count"]),
            ],
        ),
    ]
    if summary["adapters"]:
        lines.append("\nadapters:\n" + table(("adapter", "count"), summary["adapters"].items()))
    if args.check_paths:
        checks = data_config_checks(path, args.repo, strict_paths=args.strict_paths)
        lines.append("\nchecks:\n" + format_checks(checks))
        payload = {**summary, "checks": checks_payload(checks)}
    else:
        payload = summary
    emit(args, payload, "\n".join(lines))
    return 0


def validate_data(args) -> int:
    path = PresetResolver(args.repo).resolve("data", args.config).path
    checks = data_config_checks(path, args.repo, strict_paths=args.strict_paths)
    payload = checks_payload(checks)
    emit(args, payload, format_checks(checks))
    return 0 if payload["ok"] else 1


def smoke_data(args) -> int:
    # 第一版 smoke 不构建真实 DataLoader，避免在无数据/无 GPU 环境里误触发重任务。
    path = PresetResolver(args.repo).resolve("data", args.config).path
    checks = data_config_checks(path, args.repo, strict_paths=args.strict_paths)
    payload = checks_payload(checks)
    emit(args, payload, format_checks(checks))
    return 0 if payload["ok"] else 1


def compute_stats(args) -> int:
    cmd = [
        python_executable(args.repo),
        Path(args.repo) / "tools" / "data" / "compute_norm_stats.py",
        "--dataset_path",
        args.dataset_path,
        "--output_path",
        args.output_path,
        "--dataset_type",
        args.dataset_type,
        "--shard_size",
        str(args.shard_size),
        "--max_steps",
        str(args.max_steps),
        "--seed",
        str(args.seed),
    ]
    return run_process(args, cmd, cwd=args.repo)


def warmup_trajectory_stats(args) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    path = PresetResolver(args.repo).resolve("data", args.config).path
    cfg = load_yaml(path)
    from enactive.data.trajectory.sharded.builder import ensure_sharded_trajectory_norm_stats_for_config

    audit = ensure_sharded_trajectory_norm_stats_for_config(
        cfg,
        output_dir=args.output_dir,
        traj_repr=args.trajectory_representation or cfg.get("trajectory_representation") or "step_delta",
        action_horizon=args.action_horizon or cfg.get("action_horizon"),
        generator_memory_size=args.generator_memory_size,
        understander_memory_size=args.understander_memory_size,
        understander_sampling_config=cfg.get("understander_sampling"),
        cache_dir=args.cache_dir,
        max_steps=args.max_steps,
        workers=args.workers,
        expected_datasets=args.expected_datasets,
    )
    summary = None
    if args.audit_dir:
        from enactive.data.trajectory.sharded.norm_audit import write_enactive_norm_stats_audit

        summary = write_enactive_norm_stats_audit(
            audit,
            args.audit_dir,
            config_path=path,
        )
    payload = {
        "config": str(path),
        "output_dir": args.output_dir,
        "cache_dir": audit["cache_dir"],
        "counts": audit["counts"],
        "audit_dir": args.audit_dir,
        "summary": summary,
    }
    message = (
        f"enactive norm stats ready: {path}\n"
        f"cache: {audit['cache_dir']}\n"
        f"datasets: {audit['counts']['datasets']} "
        f"(computed={audit['counts']['computed']}, existing={audit['counts']['existing']})"
    )
    if summary is not None and "normalization" in summary:
        message += f"\naudit: {args.audit_dir}"
        for task, stats in summary["normalization"]["tasks"].items():
            message += (f"\n{task} yaw q01/q99: {stats['action']['q01'][3]:.4f}/"
                        f"{stats['action']['q99'][3]:.4f} deg")
    elif summary is not None:
        message += (
            f"\naudit: {args.audit_dir}\n"
            f"merged yaw q01/q99: "
            f"{summary['yaw_across_horizons']['q01_min_deg']:.4f}/"
            f"{summary['yaw_across_horizons']['q99_max_deg']:.4f} deg"
        )
    emit(args, payload, message)
    return 0


def analyze_window16_distribution(args) -> int:
    path = PresetResolver(args.repo).resolve("data", args.config).path
    cmd: list[str | Path] = [
        python_executable(args.repo),
        Path(args.repo) / "tools" / "data" / "analyze_training_window16_distribution.py",
        "--config",
        path,
        "--samples-per-dataset",
        str(args.samples_per_dataset),
        "--workers",
        str(args.workers),
        "--seed",
        str(args.seed),
        "--stride",
        str(args.stride),
        "--max-datasets",
        str(args.max_datasets),
    ]
    if args.output_dir:
        cmd.extend(["--output-dir", args.output_dir])
    if args.exhaustive:
        cmd.append("--exhaustive")
    if args.no_plots:
        cmd.append("--no-plots")
    return run_process(
        args,
        cmd,
        cwd=args.repo,
        env={"NO_ALBUMENTATIONS_UPDATE": "1"},
    )


def trajectory_studio(args) -> int:
    sources: list[Path] = []
    resolver = PresetResolver(args.repo)
    for value in args.sources:
        candidate = Path(value).expanduser()
        repo_candidate = Path(args.repo) / candidate
        if candidate.is_absolute() and candidate.exists():
            sources.append(candidate.resolve())
        elif repo_candidate.exists():
            sources.append(repo_candidate.resolve())
        else:
            sources.append(resolver.resolve("data", value).path)

    cmd: list[str | Path] = [
        python_executable(args.repo),
        "-m",
        "enactive.data.trajectory.studio",
        *sources,
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if args.format_spec:
        cmd.extend(["--format-spec", Path(args.format_spec).expanduser().resolve()])
    if args.include_demo:
        cmd.append("--include-demo")
    if getattr(args, "workspace", None):
        cmd.extend(["--workspace", Path(args.workspace).expanduser().resolve()])
    if getattr(args, "read_only", False):
        cmd.append("--read-only")
    if getattr(args, "materialize_root", None):
        cmd.extend(["--materialize-root", Path(args.materialize_root).expanduser().resolve()])
    return run_process(args, cmd, cwd=args.repo)


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="data_command", required=True)

    p_inspect = sub.add_parser("inspect", help="查看数据 YAML 摘要。")
    p_inspect.add_argument("config", help="数据 preset 或 YAML 路径。")
    p_inspect.add_argument("--check-paths", action="store_true", help="顺带检查 datasets[*].path 是否存在。")
    p_inspect.add_argument("--strict-paths", action="store_true", help="缺失数据路径时按 error 处理。")
    p_inspect.set_defaults(func=inspect_data)

    p_validate = sub.add_parser("validate", help="校验数据 YAML 结构。")
    p_validate.add_argument("config")
    p_validate.add_argument("--strict-paths", action="store_true")
    p_validate.set_defaults(func=validate_data)

    p_smoke = sub.add_parser("smoke", help="轻量 smoke：只做配置和路径层检查。")
    p_smoke.add_argument("config")
    p_smoke.add_argument("--strict-paths", action="store_true")
    p_smoke.set_defaults(func=smoke_data)

    p_stats = sub.add_parser("stats", help="计算单数据集 action normalization stats。")
    p_stats.add_argument("--dataset-path", required=True)
    p_stats.add_argument("--output-path", required=True)
    p_stats.add_argument("--dataset-type", default="VLN_CE")
    p_stats.add_argument("--shard-size", type=int, default=2048)
    p_stats.add_argument("--max-steps", type=int, default=0)
    p_stats.add_argument("--seed", type=int, default=42)
    p_stats.set_defaults(func=compute_stats)

    p_warmup = sub.add_parser(
        "warmup-trajectory-stats",
        help="按完整 sharded trajectory 配置预生成缺失 norm stats。",
    )
    p_warmup.add_argument("config", help="数据 preset 或 YAML 路径。")
    p_warmup.add_argument("--output-dir", default=None, help="未显式给 --cache-dir 时的 output-local cache 根目录。")
    p_warmup.add_argument("--trajectory-representation", default=None)
    p_warmup.add_argument("--action-horizon", type=int, default=None)
    p_warmup.add_argument("--generator-memory-size", type=int, default=None)
    p_warmup.add_argument("--understander-memory-size", type=int, default=None)
    p_warmup.add_argument(
        "--cache-dir",
        default=None,
        help="独立的 contract-addressed stats cache；不会写 datasets/*/meta。",
    )
    p_warmup.add_argument(
        "--audit-dir",
        default=None,
        help="写入逐数据源 count 检查、合并 stats 和逐 horizon yaw 分布。",
    )
    p_warmup.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="每个数据源最多统计的 step；0 表示全量，默认读取 ENACTIVE_NORM_STATS_MAX_STEPS。",
    )
    p_warmup.add_argument(
        "--workers",
        type=int,
        default=None,
        help="每个数据源的统计 worker 数；默认读取 ENACTIVE_NORM_STATS_WORKERS（否则 32）。",
    )
    p_warmup.add_argument(
        "--expected-datasets",
        type=int,
        default=None,
        help="计算前校验解析到的 enactive source 数，防止长任务误用 data config。",
    )
    p_warmup.set_defaults(func=warmup_trajectory_stats)

    p_window16 = sub.add_parser(
        "window16-distribution",
        help="分析训练前 h16 轨迹窗口分布、转向丰富度和左右平衡。",
    )
    p_window16.add_argument("config", help="数据 preset 或 YAML 路径。")
    p_window16.add_argument(
        "--output-dir",
        default=None,
        help="输出目录；默认 outputs/data/analysis/training_window16_distribution/<config-stem>。",
    )
    p_window16.add_argument("--samples-per-dataset", type=int, default=2048, help="sample 模式下每个数据集条目抽样窗口数。")
    p_window16.add_argument("--workers", type=int, default=8, help="按 dataset entry 并行的 worker 数。")
    p_window16.add_argument("--seed", type=int, default=42)
    p_window16.add_argument("--exhaustive", action="store_true", help="扫描全部窗口；大数据集会很慢。")
    p_window16.add_argument("--stride", type=int, default=1, help="exhaustive 模式下窗口步长。")
    p_window16.add_argument("--max-datasets", type=int, default=0, help="调试用，只分析前 N 个 dataset entry；0 表示全部。")
    p_window16.add_argument("--no-plots", action="store_true", help="只写 CSV/JSON/NPZ，不画 PNG。")
    p_window16.set_defaults(func=analyze_window16_distribution)

    p_studio = sub.add_parser(
        "studio",
        help="启动导航、操作和全身控制共用的轨迹数据工作台。",
    )
    p_studio.add_argument(
        "sources",
        nargs="*",
        help="数据 preset、data YAML 或 LeRobot 数据目录；不传时启动内置多形态演示。",
    )
    p_studio.add_argument("--host", default="127.0.0.1", help="监听地址。")
    p_studio.add_argument("--port", type=int, default=8050, help="监听端口。")
    p_studio.add_argument("--format-spec", help="可选字段映射 YAML/JSON。")
    p_studio.add_argument("--include-demo", action="store_true", help="真实数据源之外同时展示内置演示。")
    p_studio.add_argument(
        "--workspace",
        help="标注 JSON 工作区；默认 outputs/data/studio_annotations。",
    )
    p_studio.add_argument("--read-only", action="store_true", help="以只读模式启动，不开放标注写 API。")
    p_studio.add_argument(
        "--materialize-root",
        help="剪辑后 LeRobot v3 输出目录；默认 outputs/data/curated。",
    )
    p_studio.set_defaults(func=trajectory_studio)
