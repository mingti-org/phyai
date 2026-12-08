from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from enactive.modeling.components.catalog import component_kinds, component_specs
from enactive.modeling.components.spec import COMPONENT_CONFIG_SCOPES
from enactive.core.config.composition import compose_model_config, explain_model_config
from enactive.core.config.naming import model_config_filename_errors
from enactive.core.config.validation import ValidationReport, validate_config_bundle

from ..core.config import apply_overrides, load_yaml, parse_scalar, write_yaml
from ..core.errors import CliError
from ..core.golden_path import (
    COSMOS3_PROFILE,
    COSMOS3_REVISION,
    list_golden_paths,
    run_golden_path,
    setup_golden_path,
    verify_golden_path,
)
from ..core.model_scaffold import create_model_scaffold, normalize_model_name
from ..core.output import emit, table
from ..core.presets import PresetResolver


def _report_text(report: ValidationReport) -> str:
    if not report.issues:
        return "validation: ok"
    return table(
        ("severity", "code", "location", "message"),
        [(issue.severity, issue.code, issue.location, issue.message) for issue in report.issues],
    )


def list_components(args) -> int:
    specs = component_specs(
        kind=args.kind,
        model_type=args.model_type,
        config_scope=args.scope,
    )
    payload = {"components": [spec.to_dict() for spec in specs]}
    rows = [
        (
            spec.kind,
            spec.name,
            spec.config_scope,
            spec.status,
            ",".join(sorted(spec.compatible_model_modes)) or "all",
            spec.summary,
        )
        for spec in specs
    ]
    emit(args, payload, table(("kind", "name", "scope", "status", "models", "summary"), rows))
    return 0


def explain_model(args) -> int:
    resolver = PresetResolver(args.repo)
    ref = resolver.resolve("models", args.model)
    config = load_yaml(ref.path)
    try:
        explanation = explain_model_config(config)
    except (TypeError, ValueError) as exc:
        raise CliError(f"无法解释模型配置 {ref.path}: {exc}") from exc
    report = validate_config_bundle(model_config=config, repo=args.repo, strict_paths=args.strict_paths)
    payload = {
        "config": str(ref.path),
        "explanation": explanation,
        "validation": report.to_dict(),
    }
    stack_rows = []
    for kind, names in explanation["components"].items():
        stack_rows.append((kind, ", ".join(names)))
    capabilities = ", ".join(explanation["capabilities"]) or "<not declared>"
    text = "\n".join(
        [
            f"config: {ref.path}",
            f"model_type: {explanation['model_type']}",
            f"design: {explanation['summary']}",
            "",
            table(("slot", "component"), stack_rows),
            "",
            f"capabilities: {capabilities}",
            "",
            _report_text(report),
        ]
    )
    emit(args, payload, text)
    return 0 if report.ok else 1


def _parse_model_overrides(values: list[str]) -> list[tuple[str, Any]]:
    result = []
    for raw in values:
        if "=" not in raw:
            raise CliError(f"--set 需要 KEY=VALUE 格式: {raw!r}")
        key, value = raw.split("=", 1)
        key = key.strip()
        if not key.startswith("model."):
            key = f"model.{key}"
        result.append((key, parse_scalar(value)))
    return result


def compose_model(args) -> int:
    resolver = PresetResolver(args.repo)
    ref = resolver.resolve("models", args.base)
    base = load_yaml(ref.path)
    selections = {
        "vlm_backend": args.vlm_backend,
        "generator": args.generator,
        "generator_memory": args.generator_memory,
        "visual_memory": args.visual_memory,
        "geometry_memory": args.geometry_memory,
        "cognitive_map": args.cognitive_map,
        "state_input": args.state_input,
        "action_head": args.action_head,
    }
    try:
        result = compose_model_config(base, selections=selections)
        result = apply_overrides(result, _parse_model_overrides(args.set_values))
    except (TypeError, ValueError) as exc:
        raise CliError(f"模型组合失败: {exc}") from exc

    report = validate_config_bundle(model_config=result, repo=args.repo, strict_paths=args.strict_paths)
    if not report.ok:
        raise CliError("组合后的模型配置无效", payload=report.to_dict())
    yaml_text = yaml.safe_dump(result, sort_keys=False, allow_unicode=True)
    output = args.output
    if output is not None:
        output = output if output.is_absolute() else args.repo / output
        resolved_output = output.resolve()
        config_root = (args.repo / "scripts/configs").resolve()
        models_root = (config_root / "models").resolve()
        if resolved_output.is_relative_to(config_root):
            if resolved_output.parent != models_root:
                raise CliError(
                    "仓库内 model 配置只能直接写入 scripts/configs/models/；"
                    "实验输出请写到 scripts/configs/ 之外"
                )
            name_errors = model_config_filename_errors(resolved_output.name, result)
            if name_errors:
                raise CliError(
                    f"输出文件名不符合 model 配置命名合同: {resolved_output.name}: "
                    + "; ".join(name_errors)
                )
        if output.exists() and not args.force:
            raise CliError(f"输出文件已存在: {output}; 使用 --force 覆盖")
        if not args.dry_run:
            output.parent.mkdir(parents=True, exist_ok=True)
            write_yaml(output, result)

    payload = {
        "base": str(ref.path),
        "output": str(output) if output is not None else None,
        "written": bool(output is not None and not args.dry_run),
        "config": result,
        "validation": report.to_dict(),
    }
    if output is None or args.dry_run:
        text = yaml_text
    else:
        text = f"wrote {output}\n{_report_text(report)}"
    emit(args, payload, text)
    return 0


def create_model(args) -> int:
    try:
        model_type = normalize_model_name(args.name)
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    if args.dry_run:
        paths = [
            args.repo / "enactive" / "modeling" / "models" / model_type,
            args.repo / "scripts" / "configs" / "models" / f"enactive_{model_type}__base.yaml",
            args.repo / "docs" / "architecture" / "models" / f"enactive_{model_type}.md",
        ]
        emit(
            args,
            {"model_type": model_type, "paths": paths, "written": False},
            "\n".join(str(path) for path in paths),
        )
        return 0
    try:
        result = create_model_scaffold(args.repo, model_type)
    except (FileExistsError, ValueError) as exc:
        raise CliError(str(exc)) from exc
    next_steps = [
        f"enactive model explain enactive_{model_type}__base",
        f"enactive model compose enactive_{model_type}__base",
        f"python -m compileall enactive/modeling/models/{model_type}",
    ]
    payload = {**result.to_dict(), "written": True, "next_steps": next_steps}
    text = "\n".join(
        [
            f"created model:{model_type}",
            *[f"  {path}" for path in result.paths],
            "",
            "next:",
            *[f"  {command}" for command in next_steps],
        ]
    )
    emit(args, payload, text)
    return 0


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="model_command", required=True)

    p_components = sub.add_parser("components", help="列出可组合的 ComponentSpec。")
    p_components.add_argument("--kind", choices=component_kinds())
    p_components.add_argument("--model-type", help="按运行时架构过滤组件，如 layerwise。")
    p_components.add_argument("--scope", choices=sorted(COMPONENT_CONFIG_SCOPES), help="按配置 owner 过滤。")
    p_components.set_defaults(func=list_components)

    p_explain = sub.add_parser("explain", help="解释模型 YAML 的组件栈和能力。")
    p_explain.add_argument("model", help="model preset、文件名或 YAML 路径。")
    p_explain.add_argument("--strict-paths", action="store_true", help="本地权重路径不存在时视为错误。")
    p_explain.set_defaults(func=explain_model)

    p_compose = sub.add_parser("compose", help="从现有 model YAML 组合并输出可训练 YAML。")
    p_compose.add_argument("base", nargs="?", default="default", help="基础 model preset/YAML；默认 default。")
    p_compose.add_argument("--vlm-backend")
    p_compose.add_argument("--generator", help="生成器组件，例如 action_flow 或 video_action_flow。")
    p_compose.add_argument("--visual-memory")
    p_compose.add_argument("--generator-memory", choices=("none", "ttt"))
    p_compose.add_argument("--geometry-memory")
    p_compose.add_argument("--cognitive-map")
    p_compose.add_argument("--state-input")
    p_compose.add_argument("--action-head")
    p_compose.add_argument("--set", dest="set_values", action="append", default=[], metavar="KEY=VALUE")
    p_compose.add_argument("--output", type=Path, help="写入 YAML；未指定时输出到 stdout。")
    p_compose.add_argument("--force", action="store_true", help="允许覆盖输出文件。")
    p_compose.add_argument("--strict-paths", action="store_true")
    p_compose.set_defaults(func=compose_model)

    p_create = sub.add_parser("create", help="创建可自动发现的 EnactiveBase 模型骨架。")
    p_create.add_argument("name", help="模型类型名称，例如 my_policy。")
    p_create.set_defaults(func=create_model)

    p_golden = sub.add_parser("golden-path", help="运行公开真实 checkpoint 的端到端示例。")
    golden_sub = p_golden.add_subparsers(dest="golden_path_command", required=True)

    p_golden_list = golden_sub.add_parser("list", help="列出 Golden Path 及其可执行状态。")
    p_golden_list.set_defaults(func=list_golden_paths)

    p_golden_setup = golden_sub.add_parser("setup", help="下载并转换固定公开 checkpoint。")
    p_golden_setup.add_argument("profile", nargs="?", default=COSMOS3_PROFILE)
    p_golden_setup.add_argument("--workspace", type=Path, default=Path("outputs/golden-path/cosmos3-nano"))
    p_golden_setup.add_argument("--source-dir", type=Path, help="复用已有官方 HF snapshot，不再下载。")
    p_golden_setup.add_argument("--revision", default=COSMOS3_REVISION)
    p_golden_setup.add_argument("--max-shard-size", default="5GB")
    p_golden_setup.add_argument("--force", action="store_true", help="重建转换后的 checkpoint。")
    p_golden_setup.set_defaults(func=setup_golden_path)

    def add_run_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("profile", nargs="?", default=COSMOS3_PROFILE)
        parser.add_argument("--workspace", type=Path, default=Path("outputs/golden-path/cosmos3-nano"))

    p_golden_run = golden_sub.add_parser("run", help="用 Enactive checkpoint 复现 canonical enactive_demo.mp4。")
    add_run_args(p_golden_run)
    p_golden_run.add_argument("--device", default="cuda")
    p_golden_run.add_argument(
        "--offload-model-before-vae",
        action="store_true",
        help="VAE decode 前把逐层 MoT 主干移到 CPU，降低共享 GPU 峰值显存。",
    )
    p_golden_run.add_argument("--force", action="store_true", help="覆盖已有结果。")
    p_golden_run.set_defaults(func=run_golden_path)

    p_golden_verify = golden_sub.add_parser("verify", help="离线校验 checkpoint、manifest 和 canonical 视频。")
    add_run_args(p_golden_verify)
    p_golden_verify.set_defaults(func=verify_golden_path)
