from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    NORMALIZATION_FILENAME,
    POLICY_TOKENIZER_FILENAME,
)
from enactive.core.common.action_chunking import supported_rtc_strategies
from enactive.modeling.models.common.flow_matching_config import (
    find_retired_training_rtc_fields,
    flow_matching_padding_mode_from_model_config,
    flow_matching_loss_reduction_from_model_config,
)
from enactive.modeling.models.common.generator_attention import normalize_generator_visibility_mode
from enactive.modeling.models.common.layout_config import normalize_training_attention_execution
from enactive.modeling.models.common.model_catalog import model_stream_capabilities
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.common.operator_config import validate_saved_operator_config

from ..core.config import load_json
from ..core.errors import CliError
from ..core.output import emit, table
from ..core.validation import checkpoint_checks, checks_payload, format_checks


def _optional_config_object(config: dict[str, Any], key: str, *, label: str | None = None) -> dict[str, Any]:
    value = config.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{label or key} must be a JSON object")
    return value


def _checkpoint_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise CliError(f"Checkpoint path does not exist: {path}")
    base = path.parent if path.is_file() else path
    config_path = base / "config.json"
    config = load_json(config_path)
    dit_config = _optional_config_object(config, "dit_config")
    generator_cfg = _optional_config_object(dit_config, "generator_cfg", label="dit_config.generator_cfg")
    vlm_config = _optional_config_object(config, "vlm_config")
    validate_saved_operator_config(config)
    action_dim = config.get("action_dim") or dit_config.get("action_dim")
    if action_dim is None:
        action_dim = generator_cfg.get("action_dim")
    model_type = config.get("model_type")
    retired_rtc_fields = find_retired_training_rtc_fields(config, generator_cfg)
    if retired_rtc_fields:
        raise ValueError(
            "Checkpoint contains retired training RTC fields: "
            f"{retired_rtc_fields}. Run tools/checkpoint/migrate_artifact_schema.py first."
        )
    pi_config = ActionFlowConfig.from_dict(config) if config.get("generator_core") == "action_flow" else None
    training_attention_execution = config.get("training_attention_execution")
    if pi_config is not None:
        training_attention_execution = pi_config.training_attention_execution
        generator_cfg = (pi_config.dit_config or {}).get("generator_cfg") or {}
    elif config.get("generator_core") == "video_action_flow":
        training_attention_execution = normalize_training_attention_execution(training_attention_execution)
    try:
        capabilities = model_stream_capabilities(str(model_type), config=config)
    except ValueError:
        capabilities = None
    rtc_training_max_delay_steps = int(generator_cfg.get("rtc_training_max_delay_steps", 0) or 0)
    flow_matching_padding_mode = (
        flow_matching_padding_mode_from_model_config(config)
        if config.get("generator_core") == "action_flow" or model_type == "conditioned"
        else None
    )
    rtc_strategies = (
        supported_rtc_strategies(
            action_prefix_conditioning=capabilities.supports_action_prefix_conditioning,
            action_prefix_guidance=capabilities.supports_action_prefix_guidance,
            trained_delay=rtc_training_max_delay_steps,
        )
        if capabilities is not None
        else []
    )
    visibility_mode = config.get("generator_visibility_mode")
    if visibility_mode is not None:
        visibility_mode = normalize_generator_visibility_mode(visibility_mode)
    files = {
        "config": True,
        "metadata": (base / "vla_metadata.json").is_file(),
        "manifest": (base / CHECKPOINT_MANIFEST_FILENAME).is_file(),
        "normalization": (base / NORMALIZATION_FILENAME).is_file(),
        "action_tokenizer": (base / "action_tokenizer_config.json").is_file(),
        "policy_tokenizer": (base / POLICY_TOKENIZER_FILENAME).is_file(),
    }
    return {
        "path": path,
        "model_type": config.get("model_type"),
        "understander_backend": config.get("understander_backend") or config.get("vlm_backend"),
        "vlm_path": config.get("vlm_path"),
        "state_input_mode": config.get("state_input_mode"),
        "conditioned_action_core": config.get("conditioned_action_core"),
        "conditioned_condition_source": config.get("conditioned_condition_source"),
        "conditioned_condition_layer_index": config.get("conditioned_condition_layer_index"),
        "conditioned_condition_visual_layer_index": config.get("conditioned_condition_visual_layer_index"),
        "conditioned_condition_projector": config.get("conditioned_condition_projector"),
        "generator_attention_layout": config.get("generator_attention_layout")
        or generator_cfg.get("generator_attention_layout")
        or generator_cfg.get("generator_attention_mode"),
        "generator_visibility_mode": visibility_mode,
        "operators": config.get("operators"),
        "vlm_attention_implementation": vlm_config.get("attn_implementation"),
        "vision_qkv_layout": (
            pi_config.vision_qkv_layout if pi_config is not None else config.get("vision_qkv_layout")
        ),
        "training_attention_execution": training_attention_execution,
        "flow_matching_padding_mode": flow_matching_padding_mode,
        "flow_matching_loss_reduction": (
            flow_matching_loss_reduction_from_model_config(config)
            if config.get("generator_core") == "action_flow" or model_type == "conditioned"
            else None
        ),
        "generator_memory": config.get("generator_memory"),
        "rlt": pi_config.rlt if pi_config is not None else config.get("rlt"),
        "visual_memory": config.get("visual_memory"),
        "action_dim": action_dim,
        "rtc_training_max_delay_steps": rtc_training_max_delay_steps,
        "rtc_strategies": rtc_strategies,
        "files": files,
    }


def inspect_ckpt(args) -> int:
    path = Path(args.checkpoint).expanduser()
    try:
        summary = _checkpoint_summary(path)
    except (OSError, TypeError, ValueError) as exc:
        raise CliError(f"Cannot inspect checkpoint {path}: {exc}") from exc
    rows = [
        ("path", summary["path"]),
        ("model_type", summary["model_type"]),
        ("understander_backend", summary["understander_backend"]),
        ("vlm_path", summary["vlm_path"]),
        ("state_input_mode", summary["state_input_mode"]),
        ("conditioned_action_core", summary["conditioned_action_core"]),
        ("conditioned_condition_source", summary["conditioned_condition_source"]),
        ("conditioned_condition_layer_index", summary["conditioned_condition_layer_index"]),
        ("conditioned_condition_visual_layer_index", summary["conditioned_condition_visual_layer_index"]),
        ("conditioned_condition_projector", summary["conditioned_condition_projector"]),
        ("generator_attention_layout", summary["generator_attention_layout"]),
        ("generator_visibility_mode", summary["generator_visibility_mode"]),
        ("operators", summary["operators"]),
        ("vision_qkv_layout", summary["vision_qkv_layout"]),
        ("vlm_attention_implementation", summary["vlm_attention_implementation"]),
        ("training_attention_execution", summary["training_attention_execution"]),
        ("rlt", summary["rlt"]),
        ("flow_matching_padding_mode", summary["flow_matching_padding_mode"]),
        ("flow_matching_loss_reduction", summary["flow_matching_loss_reduction"]),
        ("visual_memory", summary["visual_memory"]),
        ("action_dim", summary["action_dim"]),
        ("rtc_training_max_delay_steps", summary["rtc_training_max_delay_steps"]),
        ("rtc_strategies", ",".join(summary["rtc_strategies"])),
    ]
    rows.extend((f"has_{key}", value) for key, value in summary["files"].items())
    emit(args, summary, table(("key", "value"), rows))
    return 0


def validate_ckpt(args) -> int:
    checks = checkpoint_checks(args.checkpoint)
    payload = checks_payload(checks)
    emit(args, payload, format_checks(checks))
    return 0 if payload["ok"] else 1


def repair_canonical_history_ckpt(args) -> int:
    from enactive.core.checkpoint.sidecars import (
        backfill_canonical_history_target_path_length_m,
    )

    manifest = backfill_canonical_history_target_path_length_m(
        args.checkpoint,
        target_path_length_m=args.target_path_length_m,
        sampling_rule=args.sampling_rule,
    )
    runtime = manifest["runtime"]
    payload = {
        "checkpoint": str(Path(args.checkpoint).expanduser()),
        "canonical_history_target_path_length_m": runtime["canonical_history_target_path_length_m"],
        "ok": True,
    }
    emit(
        args,
        payload,
        table(
            ("key", "value"),
            (
                ("checkpoint", payload["checkpoint"]),
                (
                    "canonical_history_target_path_length_m",
                    payload["canonical_history_target_path_length_m"],
                ),
                ("ok", True),
            ),
        ),
    )
    return 0


def migrate_model_type_ckpt(args) -> int:
    """Rewrite legacy checkpoint identity metadata in place."""

    from enactive.core.checkpoint.migrate import migrate_checkpoint_model_type

    try:
        results = migrate_checkpoint_model_type(
            args.checkpoint,
            recursive=bool(args.recursive),
            dry_run=bool(args.dry_run),
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        raise CliError(str(exc)) from exc

    payload = {
        "checkpoint": str(Path(args.checkpoint).expanduser()),
        "dry_run": bool(args.dry_run),
        "recursive": bool(args.recursive),
        "files": [result.to_dict() for result in results],
        "changed": sum(1 for result in results if result.changed),
        "ok": True,
    }
    rows = [(result.path, result.model_type, result.changed) for result in results]
    text = table(("config", "model_type", "changed"), rows)
    if not rows:
        text = "no config.json files found"
    emit(args, payload, text)
    return 0


def consolidate_ckpt(args) -> int:
    from enactive.core.checkpoint.consolidate import consolidate

    repo = Path(args.repo)
    model_config = args.model_config or str(
        repo / "scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml"
    )
    data_config = args.data_config
    runtime_config = args.runtime_config or str(repo / "scripts/configs/runtime/vla__navigation_fut70_none30.yaml")
    result = consolidate(
        args.checkpoint,
        args.output,
        model_config=model_config,
        data_config=data_config,
        runtime_config=runtime_config,
        init_path=args.init_path,
        via_torch_save=args.via_torch_save,
    )
    rows = [
        ("checkpoint", result["checkpoint"]),
        ("global_step", result["global_step"]),
        ("output", result["output"]),
        ("num_keys", result["num_keys"]),
        ("missing", len(result["missing"])),
        ("unexpected", len(result["unexpected"])),
        ("parameter_precision", result["parameter_precision"]),
        ("parameter_dtype", result["parameter_dtype"]),
        ("sidecars", ",".join(result["sidecars_copied"]) or "<none>"),
        ("ok", result["ok"]),
    ]
    emit(args, result, table(("key", "value"), rows))
    return 0 if result["ok"] else 1


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="ckpt_command", required=True)

    from .export_init import register_export_init
    register_export_init(sub)

    p_inspect = sub.add_parser("inspect", help="查看 checkpoint 关键配置。")
    p_inspect.add_argument("checkpoint")
    p_inspect.set_defaults(func=inspect_ckpt)

    p_validate = sub.add_parser("validate", help="检查推理/评测所需 sidecar 是否齐全。")
    p_validate.add_argument("checkpoint")
    p_validate.set_defaults(func=validate_ckpt)

    p_repair_history = sub.add_parser(
        "repair-canonical-history",
        help="为旧 navigation 训练 checkpoint 回填已确认的 canonical history 米制合同。",
    )
    p_repair_history.add_argument("checkpoint")
    p_repair_history.add_argument(
        "--target-path-length-m",
        type=float,
        required=True,
        help="训练时实际使用的正数米制目标；命令不会自动猜测。",
    )
    p_repair_history.add_argument(
        "--sampling-rule",
        choices=("arc_length_v1", "event_spatial_v1"),
        required=True,
        help="Verified training-time canonical sampling algorithm.",
    )
    p_repair_history.set_defaults(func=repair_canonical_history_ckpt)

    p_migrate_model_type = sub.add_parser(
        "migrate-model-type",
        help="把受支持的旧 checkpoint 模型身份原地迁移为当前 model_type。",
    )
    p_migrate_model_type.add_argument(
        "checkpoint",
        help="checkpoint 目录或 config.json；--recursive 可迁移目录下的全部 config.json。",
    )
    p_migrate_model_type.add_argument(
        "--recursive",
        action="store_true",
        help="递归处理目录中的 config.json；写入前先完成全部冲突检查。",
    )
    p_migrate_model_type.add_argument(
        "--dry-run",
        action="store_true",
        help="只显示将要迁移的文件，不写入磁盘。",
    )
    p_migrate_model_type.set_defaults(func=migrate_model_type_ckpt)

    p_cons = sub.add_parser(
        "consolidate",
        help="把 FSDP DCP checkpoint 按 manifest 的参数精度合并导出成 HF 格式。",
    )
    p_cons.add_argument("checkpoint", help="checkpoint-N 目录（含 pytorch_model_fsdp_0/*.distcp）。")
    p_cons.add_argument("--output", required=True, help="输出 HF 目录。")
    p_cons.add_argument(
        "--model-config",
        dest="model_config",
        default=None,
        help="训练用 model config yaml；默认 enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml。",
    )
    p_cons.add_argument(
        "--data-config",
        dest="data_config",
        required=True,
        help="训练用 data config yaml；必须显式指定，checkpoint 不保存数据集配置。",
    )
    p_cons.add_argument(
        "--runtime-config",
        dest="runtime_config",
        default=None,
        help="训练用 runtime config yaml；默认 upload_all_pose b8 multinode nosummary。",
    )
    p_cons.add_argument(
        "--init-path",
        dest="init_path",
        default=None,
        help="用于重建此旧版 FSDP 模型的完整初始 checkpoint。",
    )
    p_cons.add_argument(
        "--via-torch-save",
        dest="via_torch_save",
        action="store_true",
        help="排障：先 dcp_to_torch_save 合并成 .pth 再 load（双倍内存）。",
    )
    p_cons.set_defaults(func=consolidate_ckpt)
