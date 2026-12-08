from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ..core.config import data_config_display_kind, load_yaml, selected_runtime_recipe
from ..core.errors import CliError
from ..core.output import emit, table
from ..core.presets import CONFIG_DIRS, PresetResolver, normalize_kind
from enactive.core.config.composition import selected_components
from enactive.core.config.validation import validate_config_bundle
from enactive.data.vla import resolve_valid_action_dim_from_config
from enactive.modeling.models.common.generator_attention import normalize_generator_visibility_mode
from enactive.core.config.visual_memory import visual_memory_config_from_model


def _summarize_yaml(kind: str, path: Path) -> dict[str, Any]:
    data = load_yaml(path)
    summary: dict[str, Any] = {
        "kind": kind,
        "path": path,
        "top_level_keys": sorted(data.keys()),
    }
    if kind == "models":
        model = data.get("model") or {}
        try:
            components = selected_components(data)
        except (TypeError, ValueError) as exc:
            raise CliError(f"{path}: {exc}") from exc
        if "rlt_head" in model:
            summary["rlt_head"] = model["rlt_head"]
        visibility_mode = model.get("generator_visibility_mode")
        if visibility_mode is not None:
            visibility_mode = normalize_generator_visibility_mode(visibility_mode)
        summary.update(
            {
                "model_type": model.get("model_type"),
                "generator_core": model.get("generator_core"),
                "generator_memory": model.get("generator_memory"),
                "understander_backend": next(iter(components.get("vlm_backend", [])), None),
                "understander_architecture": model.get("understander_architecture"),
                "action_dim": model.get("action_dim"),
                "state_input_mode": model.get("state_input_mode"),
                "conditioned_action_core": model.get("conditioned_action_core"),
                "conditioned_condition_source": model.get("conditioned_condition_source"),
                "conditioned_condition_layer_index": model.get("conditioned_condition_layer_index"),
                "conditioned_condition_visual_layer_index": model.get("conditioned_condition_visual_layer_index"),
                "conditioned_condition_projector": model.get("conditioned_condition_projector"),
                "generator_attention_layout": model.get("generator_attention_layout"),
                "generator_visibility_mode": visibility_mode,
                "operators": model.get("operators"),
                "vision_qkv_layout": model.get("vision_qkv_layout"),
                "vlm_attention_implementation": (model.get("vlm_config") or {}).get("attn_implementation"),
                "flow_matching_loss_reduction": model.get("flow_matching_loss_reduction"),
                "training_attention_execution": model.get("training_attention_execution"),
                "rlt": model.get("rlt"),
                "visual_memory": visual_memory_config_from_model(model),
                "visual_memory_type": model.get("visual_memory_type"),
                "geometry_memory": model.get("geometry_memory"),
                "cognitive_map": model.get("cognitive_map")
                if "cognitive_map" in model
                else model.get("cognitive_map_enabled"),
                "latent_action": model.get("latent_action"),
                "action_factorization": model.get("action_factorization"),
            }
        )
    elif kind == "runtime":
        recipe = selected_runtime_recipe(data, path)
        runtime = data.get("runtime") or {}
        training = data.get("training") or {}
        if recipe is not None:
            return {**summary, "recipe": recipe, "runtime": runtime, "training": training}
        summary.update(
            {
                "prompt_path": runtime.get("prompt_path"),
                "context_mix": runtime.get("context_mix"),
                "image_training_augmentation": runtime.get("image_training_augmentation", "random"),
                "enable_summary": runtime.get("enable_summary"),
                "compute_precision": runtime.get("compute_precision"),
                "parameter_precision": runtime.get("parameter_precision"),
                "parameter_precision_overrides": runtime.get("parameter_precision_overrides"),
                "optimizer_precision": runtime.get("optimizer_precision"),
                "reduction_precision": runtime.get("reduction_precision"),
                "export_precision": runtime.get("export_precision"),
                "batch_size": training.get("per_device_train_batch_size"),
                "gradient_accumulation_steps": training.get("gradient_accumulation_steps"),
                "learning_rate": training.get("learning_rate"),
                "report_to": training.get("report_to"),
            }
        )
    elif kind == "data":
        datasets = data.get("datasets") or []
        summary.update(
            {
                "data_kind": data_config_display_kind(datasets),
                "trajectory_representation": data.get("trajectory_representation", "step_delta"),
                "action_horizon": data.get("action_horizon"),
                "valid_action_dim": resolve_valid_action_dim_from_config(data),
                "source_count": len(datasets),
            }
        )
    elif kind == "accelerate":
        summary.update(
            {
                "distributed_type": data.get("distributed_type"),
                "num_processes": data.get("num_processes"),
                "num_machines": data.get("num_machines"),
                "mixed_precision": data.get("mixed_precision"),
            }
        )
    return summary


def _format_summary(summary: dict[str, Any]) -> str:
    rows = [(key, value) for key, value in summary.items() if key not in {"top_level_keys"}]
    rows.append(("top_level_keys", ", ".join(summary.get("top_level_keys") or [])))
    return table(("key", "value"), rows)


def list_configs(args) -> int:
    resolver = PresetResolver(args.repo)
    kinds = [normalize_kind(args.kind)] if args.kind else ["models", "data", "runtime", "accelerate"]
    payload = {}
    lines = []
    for kind in kinds:
        refs = resolver.list(kind)
        payload[kind] = refs
        lines.append(f"[{kind}]")
        if refs:
            lines.append(table(("name", "path", "description"), [(r.name, r.path, r.description) for r in refs]))
        else:
            # preset 之外仍可直接传 scripts/configs 对应子目录中的完整文件名。
            dirs = ", ".join(CONFIG_DIRS.get(kind, ()))
            lines.append(f"  <no presets>; fallback dirs: {dirs}")
    emit(args, payload, "\n\n".join(lines))
    return 0


def resolve_config(args) -> int:
    resolver = PresetResolver(args.repo)
    ref = resolver.resolve(args.kind, args.name)
    emit(args, ref, str(ref.path))
    return 0


def inspect_config(args) -> int:
    resolver = PresetResolver(args.repo)
    requested = {
        "models": args.model,
        "data": args.data,
        "runtime": args.runtime,
        "accelerate": args.accelerate,
    }
    summaries: list[dict[str, Any]] = []
    for kind, value in requested.items():
        if not value:
            continue
        ref = resolver.resolve(kind, value)
        summaries.append(_summarize_yaml(kind, ref.path))
    if not summaries:
        raise SystemExit("请至少传入 --model/--data/--runtime/--accelerate 中的一个")
    text = "\n\n".join(_format_summary(item) for item in summaries)
    emit(args, {"configs": summaries}, text)
    return 0


def validate_config(args) -> int:
    resolver = PresetResolver(args.repo)
    requested = {
        "models": args.model,
        "data": args.data,
        "runtime": args.runtime,
        "accelerate": args.accelerate,
    }
    if not any(requested.values()):
        requested.update({"models": "default", "data": "default", "runtime": "default"})

    loaded: dict[str, dict[str, Any] | None] = {}
    paths: dict[str, str] = {}
    for kind, value in requested.items():
        if value is None:
            loaded[kind] = None
            continue
        ref = resolver.resolve(kind, value)
        loaded[kind] = load_yaml(ref.path)
        paths[kind] = str(ref.path)
    report = validate_config_bundle(
        model_config=loaded.get("models"),
        data_config=loaded.get("data"),
        runtime_config=loaded.get("runtime"),
        accelerate_config=loaded.get("accelerate"),
        repo=args.repo,
        strict_paths=args.strict_paths,
        training_yaml_sources={
            scope: paths[kind]
            for scope, kind in (("model", "models"), ("runtime", "runtime"))
            if kind in paths
        },
    )
    payload = {"configs": paths, **report.to_dict()}
    if report.issues:
        text = table(
            ("severity", "code", "location", "message"),
            [(issue.severity, issue.code, issue.location, issue.message) for issue in report.issues],
        )
    else:
        text = "config validation: ok"
    emit(args, payload, text)
    return 0 if report.ok else 1


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="config_command", required=True)

    p_list = sub.add_parser("list", help="列出 preset。")
    p_list.add_argument("kind", nargs="?", choices=["model", "models", "data", "runtime", "accelerate"])
    p_list.set_defaults(func=list_configs)

    p_resolve = sub.add_parser("resolve", help="把 preset 名解析成真实文件路径。")
    p_resolve.add_argument("kind", choices=["model", "models", "data", "runtime", "accelerate"])
    p_resolve.add_argument("name")
    p_resolve.set_defaults(func=resolve_config)

    p_inspect = sub.add_parser("inspect", help="快速查看 YAML 中最关键的字段。")
    p_inspect.add_argument("--model")
    p_inspect.add_argument("--data")
    p_inspect.add_argument("--runtime")
    p_inspect.add_argument("--accelerate")
    p_inspect.set_defaults(func=inspect_config)

    p_validate = sub.add_parser("validate", help="校验离线 Actor–Critic 配方或 SFT 配置组合。")
    p_validate.add_argument("--model")
    p_validate.add_argument("--data")
    p_validate.add_argument("--runtime", help="离线 Actor–Critic Runtime 可单独校验，或与声明 rlt_head 的 Stage 2 Model 一起校验。")
    p_validate.add_argument("--accelerate")
    p_validate.add_argument("--strict-paths", action="store_true", help="本地路径不存在时视为错误。")
    p_validate.set_defaults(func=validate_config)
