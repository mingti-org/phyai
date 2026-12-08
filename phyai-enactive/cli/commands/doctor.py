from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from ..core.output import emit
from ..core.errors import CliError
from ..core.presets import PresetResolver
from ..core.validation import (
    Check,
    checkpoint_checks,
    checks_payload,
    data_config_checks,
    doctor_checks,
    format_checks,
)
from .sft import DEFAULT_DATA, DEFAULT_MODEL, DEFAULT_RUNTIME, _suggest_accelerate


def _smoke_workspace(args) -> Path:
    return args.workspace if args.workspace.is_absolute() else args.repo / args.workspace


def doctor_smoke(args) -> int:
    from enactive.evaluation.diagnostics.smoke import prepare_smoke, run_smoke

    workspace = _smoke_workspace(args)
    action = args.smoke_action or "all"
    if args.dry_run:
        emit(
            args,
            {"ok": True, "action": action, "workspace": str(workspace), "executed": False},
            f"would run smoke action {action!r} in {workspace}",
        )
        return 0

    manifest = None
    result = None
    try:
        if action in {"all", "setup"}:
            manifest = prepare_smoke(workspace, force=args.force or action == "all")
        if action in {"all", "run"}:
            result = run_smoke(workspace)
    except (FileExistsError, FileNotFoundError) as exc:
        hint = "; run 'enactive doctor smoke setup' first" if action == "run" else ""
        raise CliError(f"{exc}{hint}") from exc

    ok = result is None or bool(result["ok"])
    payload = {
        "ok": ok,
        "action": action,
        "workspace": str(workspace),
        "manifest": manifest,
        "result": result,
    }
    rows = [("status", "ok" if ok else "failed"), ("action", action), ("workspace", workspace)]
    if result is not None:
        rows.extend(
            [
                ("samples", result["sample_count"]),
                ("endpoint_mse", result["endpoint_mse"]),
                ("max_abs_error", result["max_abs_error"]),
                ("result", workspace / "result.json"),
            ]
        )
    emit(args, payload, "\n".join(f"{key}: {value}" for key, value in rows))
    return 0 if ok else 1


def doctor(args) -> int:
    checks = doctor_checks(args.repo)
    if args.evtbench:
        command = [
            str(args.repo / ".venv/bin/python"), "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from enactive.runtime.simulator.evtbench_worker import check_sdk; print(check_sdk())",
            str(args.repo / "benchmarks/EVTBench"),
        ]
        try:
            result = subprocess.run(command, cwd=args.repo, capture_output=True, text=True, check=False)
            ok = result.returncode == 0
            detail = result.stdout.strip() if ok else result.stderr.strip()
        except OSError as exc:
            ok, detail = False, str(exc)
        if not ok:
            detail += "\nSee docs/closed_loop/evtbench.md and run `uv sync --locked --group evtbench`."
        checks.append(Check("EVTBench SDK", ok, "error", detail))
    train_default_payload = None
    if args.checkpoint:
        checks.extend(checkpoint_checks(args.checkpoint))
    if args.data:
        data_path = PresetResolver(args.repo).resolve("data", args.data).path
        checks.extend(data_config_checks(data_path, args.repo, strict_paths=args.strict_paths))
    if args.train_default:
        resolver = PresetResolver(args.repo)
        model_ref = resolver.resolve("models", DEFAULT_MODEL)
        data_ref = resolver.resolve("data", DEFAULT_DATA)
        runtime_ref = resolver.resolve("runtime", DEFAULT_RUNTIME)
        suggestion = _suggest_accelerate(resolver, model_ref, args.repo, profile=args.gpu_profile)
        train_default_payload = {
            "model": model_ref.path,
            "data": data_ref.path,
            "runtime": runtime_ref.path,
            "accelerate_suggestion": suggestion,
        }
    payload = checks_payload(checks)
    if train_default_payload is not None:
        payload["train_default"] = train_default_payload
    text = format_checks(checks)
    if train_default_payload is not None:
        lines = [
            "",
            "default train:",
            f"  model: {train_default_payload['model']}",
            f"  data: {train_default_payload['data']}",
            f"  runtime: {train_default_payload['runtime']}",
        ]
        suggestion = train_default_payload.get("accelerate_suggestion") or {}
        if suggestion:
            lines.append(
                "  accelerate: "
                f"{suggestion.get('preset_name')} "
                f"(profile={suggestion.get('profile')}, runtime owns batch)"
            )
        text += "\n" + "\n".join(lines)
    emit(args, payload, text)
    return 0 if payload["ok"] else 1


def register(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--evtbench", action="store_true", help="检查仓库解释器中的 EVTBench、Bullet 和 NumPy 绑定。")
    parser.add_argument("--checkpoint", help="顺带检查 checkpoint。")
    parser.add_argument("--data", help="顺带检查数据 YAML。")
    parser.add_argument("--strict-paths", action="store_true", help="数据路径缺失时按 error 处理。")
    parser.add_argument("--train-default", action="store_true", help="顺带解析默认训练三件套和 accelerate 推荐。")
    parser.add_argument("--gpu-profile", default="balanced", choices=["safe", "balanced", "aggressive"], help="--train-default 的 GPU 推荐策略。")
    parser.set_defaults(func=doctor)

    sub = parser.add_subparsers(dest="doctor_command")
    p_smoke = sub.add_parser("smoke", help="诊断 wheel、console script、checkpoint load 和 get_action。")
    p_smoke.add_argument("smoke_action", nargs="?", choices=["all", "setup", "run"], default="all")
    p_smoke.add_argument("--workspace", type=Path, default=Path("outputs/smoke"), help="smoke 工作目录。")
    p_smoke.add_argument("--force", action="store_true", help="setup 时覆盖已有 fixture。")
    p_smoke.set_defaults(func=doctor_smoke)
