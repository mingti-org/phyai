"""Prepare a complete policy from model-owned export contracts before training."""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from cli.core.config import add_override_argument, load_yaml, materialize_overrides
from cli.core.output import emit
from cli.core.presets import PresetResolver
from enactive.training.sft.args import ComponentExportArguments, ModelArguments


def register_export_init(subparsers):
    parser = subparsers.add_parser("export-init", help="从组件权重显式制作训练起点。")
    parser.add_argument("model", help="Model preset or YAML")
    parser.add_argument("data", help="Data preset or YAML supplying the action horizon")
    parser.add_argument("--runtime", help="Runtime preset or YAML supplying prompt and artifact contracts")
    add_override_argument(parser)
    parser.add_argument("--output", required=True, help="New checkpoint directory")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    for item in fields(ComponentExportArguments):
        if item.name in {"force_export_init", "tokenizer_path"}:
            continue
        flag = "--" + item.name.replace("_", "-")
        if isinstance(item.default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=item.default)
        else:
            parser.add_argument(flag, default=item.default, help=item.metadata.get("help"))
    parser.set_defaults(func=export_init)


def export_init(args):
    from enactive.core.checkpoint.export_coordination import CheckpointExportLock

    resolver = PresetResolver(args.repo)
    paths = {
        "model": resolver.resolve("models", args.model).path,
        "data": resolver.resolve("data", args.data).path,
    }
    if args.runtime:
        paths["runtime"] = resolver.resolve("runtime", args.runtime).path
    target = Path(args.output).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with CheckpointExportLock(target.parent / f".{target.name}.export.lock", timeout_s=7200):
        if target.exists():
            raise FileExistsError(f"Choose a new export directory: {target}")
        with TemporaryDirectory(prefix=f".{target.name}.", dir=target.parent) as temporary:
            effective_paths = materialize_overrides(paths, args.override, Path(temporary))
            staged = Path(temporary) / "checkpoint"
            _export_checkpoint(args, effective_paths, staged)
            staged.rename(target)
    emit(args, {"checkpoint": str(target)}, str(target))
    return 0


def _export_checkpoint(args, paths: dict[str, Path], staged: Path) -> None:
    import torch
    from enactive.core.checkpoint.policy_contract import normalize_online_policy_contract
    from enactive.core.checkpoint.training_init import check_understander_architecture, validate_training_init
    from enactive.modeling.components.vlm.base import infer_understander_backend_name_from_hf_config
    from enactive.modeling.models.common.registry import resolve_enactive_model_class
    from enactive.training.sft.cli_config import expand_yaml_config_args, parse_training_options
    from enactive.training.sft.model_wiring import apply_action_dataset_spec_to_args, resolve_action_dataset_spec

    argv = ["--model_config_path", str(paths["model"]), "--vla_dataset_config_path", str(paths["data"])]
    if "runtime" in paths:
        argv += ["--train_runtime_config_path", str(paths["runtime"])]
    options = parse_training_options(expand_yaml_config_args(argv))
    model_args = ModelArguments(
        **{item.name: getattr(options, item.name) for item in fields(ModelArguments) if item.init}
    )
    component = ComponentExportArguments(
        **{f.name: getattr(args, f.name, f.default) for f in fields(ComponentExportArguments)}
    )
    if component.vlm_path and component.source_checkpoint:
        raise ValueError("Choose --vlm-path or --source-checkpoint for an export")
    if component.vlm_path:
        from transformers import AutoConfig

        vlm = AutoConfig.from_pretrained(component.vlm_path, local_files_only=True)
        backend = infer_understander_backend_name_from_hf_config(vlm)
        if model_args.understander_backend not in (None, "auto", backend):
            raise ValueError(f"understander_backend: requested={model_args.understander_backend!r}, source={backend!r}")
        check_understander_architecture(model_args.understander_architecture, vlm.to_dict())
    model = SimpleNamespace(**vars(model_args), **vars(component))
    spec = resolve_action_dataset_spec(options, model_action_dim=model.action_dim)
    apply_action_dataset_spec_to_args(options, spec)
    cls = resolve_enactive_model_class(model.model_type)
    kwargs, _ = cls.prepare_init_export_contract(
        model,
        options,
        action_dim=model.action_dim,
        action_horizon=spec.action_horizon,
        torch_dtype=getattr(torch, args.dtype),
        runtime_args=options,
    )
    kwargs["online_policy_contract"] = normalize_online_policy_contract(
        options.online_policy_contract, model_family=model.model_type
    )
    cls.export_init_checkpoint(output_dir=str(staged), **kwargs)
    validate_training_init(staged, load_yaml(paths["model"]), spec.raw_config)
