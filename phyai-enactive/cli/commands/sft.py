from __future__ import annotations

import argparse
import ipaddress
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from ..core.config import add_override_argument, load_yaml, materialize_overrides, write_yaml
from ..core.errors import CliError
from ..core.gpu import (
    DEFAULT_BASE_OVERHEAD_GB,
    GPU_PROFILES,
    detect_gpus,
    pick_accelerate_for_profile,
)
from ..core.presets import ConfigRef, PresetResolver
from ..core.process import run_process
from ..core.validation import training_checkpoint
from enactive.core.config.accelerate_materialization import (
    DEFAULT_ACCELERATE_BACKEND,
    materialize_accelerate_config_for_model,
    preferred_accelerate_backend_for_training,
    resolve_accelerate_launch_world_size,
    resolved_accelerate_configs_match,
)
from enactive.core.config.validation import validate_config_bundle
from enactive.training.sft.batch_contract import (
    AUTO_PER_DEVICE_BATCH_SIZE,
    derive_per_device_train_batch_size,
)
from enactive.training.sft.cli_config import training_runtime_sections


RESOLVED_CONFIG_DIRNAME = "resolved_configs"


DEFAULT_MODEL = "layerwise-qwen3-vl-action-video-vit-gen"
DEFAULT_DATA = "upload-all-h16"
DEFAULT_RUNTIME = "mix-vlnbpe"


def _validate_multinode_cli_contract(args) -> None:
    nodes = int(args.nodes if args.nodes is not None else 1)
    if nodes < 1:
        raise CliError(f"--nodes must be positive; got {nodes}")
    if args.gpus_per_node is not None and int(args.gpus_per_node) < 1:
        raise CliError(f"--gpus-per-node must be positive; got {args.gpus_per_node}")
    if args.node_rank is not None and not 0 <= int(args.node_rank) < nodes:
        raise CliError(f"--node-rank must be in [0, {nodes}); got {args.node_rank}")
    if args.master_port is not None and not 1 <= int(args.master_port) <= 65535:
        raise CliError(f"--master-port must be in [1, 65535]; got {args.master_port}")
    if nodes == 1:
        return

    missing = [
        flag
        for flag, value in (
            ("--node-rank", args.node_rank),
            ("--gpus-per-node", args.gpus_per_node),
            ("--main-ip", args.main_ip),
            ("--master-port", args.master_port),
            ("--output", args.output),
        )
        if value is None
    ]
    if missing:
        raise CliError(
            "multi-node training requires an explicit rendezvous and local output contract on "
            f"every node; missing {', '.join(missing)}"
        )
    endpoint = str(args.main_ip).strip()
    try:
        main_ip = ipaddress.ip_address(endpoint)
    except ValueError:
        hostname = endpoint.rstrip(".")
        labels = hostname.split(".")
        valid_hostname = (
            0 < len(hostname) <= 253
            and hostname.lower() != "localhost"
            and not hostname.lower().endswith(".localhost")
            and not (len(labels) == 4 and all(label.isdigit() for label in labels))
            and all(
                0 < len(label) <= 63
                and re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?", label)
                for label in labels
            )
        )
        if not valid_hostname:
            raise CliError(
                "--main-ip must be a reachable hostname, IPv4 address, or IPv6 address "
                f"for rank 0; got {args.main_ip!r}"
            ) from None
        return
    if main_ip.is_loopback or main_ip.is_unspecified:
        raise CliError(
            "--main-ip must be a reachable non-loopback hostname, IPv4 address, or IPv6 "
            f"address for rank 0; got {main_ip}"
        )


def _visible_cuda_count(value: str | None) -> int | None:
    if value is None:
        return None
    devices = [item.strip() for item in str(value).split(",") if item.strip()]
    if not devices:
        raise CliError("--cuda must contain at least one device")
    return len(devices)


def _suggest_accelerate(
    resolver: PresetResolver,
    model_ref,
    repo: Path,
    *,
    runtime_config: dict[str, Any] | None = None,
    profile: str = "balanced",
    process_count: int | None = None,
) -> dict | None:
    """Return a pick_accelerate result for the chosen model, or ``None``."""
    info = detect_gpus()
    if info is None:
        return None
    if process_count is not None:
        info = type(info)(name=info.name, count=int(process_count), vram_gb=info.vram_gb)
    entry = _model_preset_entry(resolver, model_ref, repo)
    per_sample = entry.get("vram_per_sample_gb")
    if per_sample is None:
        per_sample = 1.0
    overhead = entry.get("base_vram_overhead_gb", DEFAULT_BASE_OVERHEAD_GB)
    accel_entries = resolver.load("accelerate").get("entries") or {}
    prefer_backend = preferred_accelerate_backend_for_training(
        runtime_config,
        model_preset_entry=entry,
    )
    result = pick_accelerate_for_profile(
        gpu=info,
        vram_per_sample_gb=float(per_sample),
        base_overhead_gb=float(overhead),
        accelerate_entries=accel_entries,
        profile=profile,
        prefer_backend=prefer_backend,
    )
    if prefer_backend != DEFAULT_ACCELERATE_BACKEND and not str(result.get("preset_name") or "").startswith(
        prefer_backend
    ):
        result["preset_name"] = None
        result["rationale"] = f"no compatible {prefer_backend} topology exists"
    result["gpu"] = info
    return result


def _model_preset_entry(resolver: PresetResolver, model_ref, repo: Path) -> dict[str, Any]:
    entries = resolver.load("models").get("entries") or {}
    # PresetResolver puts the user-typed alias on ConfigRef.name; match by
    # resolved path instead so vram_per_sample_gb lookup works through aliases.
    if model_ref.path.is_absolute():
        try:
            target_rel = str(model_ref.path.relative_to(repo.resolve()))
        except ValueError:
            target_rel = str(model_ref.path)
    else:
        target_rel = str(model_ref.path)
    entry = next(
        (e for e in entries.values() if str(e.get("path")) == target_rel),
        None,
    )
    if entry is None:
        entry = entries.get(model_ref.name)
    return dict(entry or {})


def _resolve_training_accelerate(
    args,
    resolver: PresetResolver,
    model_ref: ConfigRef,
    runtime_config: dict[str, Any],
    explicit_world_size: int | None,
) -> ConfigRef | None:
    if args.accelerate:
        return resolver.resolve("accelerate", args.accelerate)

    preferred_backend = preferred_accelerate_backend_for_training(
        runtime_config,
        model_preset_entry=_model_preset_entry(resolver, model_ref, args.repo),
    )
    if preferred_backend != DEFAULT_ACCELERATE_BACKEND and explicit_world_size is not None:
        topology = f"{preferred_backend}-g{explicit_world_size}"
        try:
            ref = resolver.resolve("accelerate", topology)
        except CliError as exc:
            raise CliError(
                f"{preferred_backend} requires a matching FSDP topology; "
                f"no preset exists for {explicit_world_size} processes"
            ) from exc
        reason = f"from the explicit {explicit_world_size}-process training layout"
    else:
        suggestion = _suggest_accelerate(
            resolver,
            model_ref,
            args.repo,
            runtime_config=runtime_config,
            profile=args.gpu_profile,
            process_count=explicit_world_size,
        )
        if suggestion and suggestion.get("preset_name"):
            topology = suggestion["preset_name"]
            ref = resolver.resolve("accelerate", topology)
            info = suggestion["gpu"]
            reason = f"for {info.count}×{info.name}; pass --accelerate <name> to override"
        elif explicit_world_size is not None and explicit_world_size > 1:
            topology = f"g{explicit_world_size}"
            try:
                ref = resolver.resolve("accelerate", topology)
            except CliError:
                return None
            reason = f"from the explicit {explicit_world_size}-process layout"
        else:
            return None
    if not args.quiet:
        print(f"[enactive train] Selected accelerate={topology} {reason}.", file=sys.stderr)
    return ref


def _materialize_auto_batch(
    runtime_config: dict[str, Any],
    *,
    world_size: int | None,
) -> dict[str, Any]:
    try:
        runtime_config = training_runtime_sections(runtime_config)
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    training = runtime_config.get("training")
    if not isinstance(training, dict):
        return runtime_config
    raw_batch = training.get("per_device_train_batch_size")
    if not (isinstance(raw_batch, str) and raw_batch.strip().lower() == AUTO_PER_DEVICE_BATCH_SIZE):
        return runtime_config
    if world_size is None:
        raise CliError(
            "training.per_device_train_batch_size=auto requires --accelerate, --cuda, "
            "or --gpus-per-node so the global batch can be materialized"
        )
    runtime = runtime_config.get("runtime") or {}
    expected = runtime.get("expected_global_batch_size") if isinstance(runtime, dict) else None
    if expected is None:
        raise CliError(
            "training.per_device_train_batch_size=auto requires runtime.expected_global_batch_size"
        )
    try:
        per_device = derive_per_device_train_batch_size(
            expected_global_batch_size=int(expected),
            world_size=int(world_size),
            gradient_accumulation_steps=int(training.get("gradient_accumulation_steps", 1)),
        )
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    resolved = dict(runtime_config)
    resolved["training"] = {**training, "per_device_train_batch_size": per_device}
    return resolved


def _default_output_dir(repo: Path, *, model_path: Path, runtime_path: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return repo / "output" / f"{model_path.stem}_{runtime_path.stem}_{timestamp}"


def _write_resolved_yaml(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        existing = load_yaml(path)
        if existing == payload or (
            path.name == "accelerate.yaml" and resolved_accelerate_configs_match(existing, payload)
        ):
            return
        raise CliError(f"resolved training config differs from the existing run contract: {path}")
    write_yaml(path, payload)


def _persist_resolved_configs(
    *,
    repo: Path,
    output_dir: Path,
    configs: dict[str, dict[str, Any]],
    sources: dict[str, Path | None],
    overrides: list[str],
    world_size: int | None,
    init_checkpoint: str | None = None,
) -> tuple[dict[str, Path], Path | None]:
    resolved_dir = output_dir / RESOLVED_CONFIG_DIRNAME
    resolved_dir.mkdir(parents=True, exist_ok=True)
    persisted: dict[str, Path] = {}
    for kind in ("model", "data", "runtime"):
        target = resolved_dir / f"{kind}.yaml"
        _write_resolved_yaml(target, configs[kind])
        persisted[kind] = target
    accelerate_path = None
    accelerate_config = configs.get("accelerate")
    if accelerate_config is not None:
        accelerate_path = resolved_dir / "accelerate.yaml"
        _write_resolved_yaml(accelerate_path, accelerate_config)

    def source_reference(value: Path | None) -> str | None:
        if value is None:
            return None
        resolved = value.expanduser().resolve()
        try:
            return str(resolved.relative_to(repo.expanduser().resolve()))
        except ValueError:
            return str(resolved)

    source_payload: dict[str, Any] = {
        "schema_version": 1,
        "sources": {key: source_reference(value) for key, value in sources.items()},
        "overrides": list(overrides),
        "world_size": world_size,
    }
    manifest = resolved_dir / "sources.yaml"
    if init_checkpoint is not None:
        source_payload["init_checkpoint"] = init_checkpoint
    elif manifest.is_file():
        # A resume retains the original run provenance without reopening its init.
        original = load_yaml(manifest).get("init_checkpoint")
        if original is not None:
            source_payload["init_checkpoint"] = original
    _write_resolved_yaml(manifest, source_payload)
    return persisted, accelerate_path


def train(args) -> int:
    _validate_multinode_cli_contract(args)
    resolver = PresetResolver(args.repo)
    model_ref = resolver.resolve("models", args.model_config or args.model, default=DEFAULT_MODEL)
    data_ref = resolver.resolve("data", args.data_config or args.data, default=DEFAULT_DATA)
    runtime_ref = resolver.resolve("runtime", args.runtime, default=DEFAULT_RUNTIME)

    config_paths = {
        "model": model_ref.path,
        "data": data_ref.path,
        "runtime": runtime_ref.path,
    }
    nodes = args.nodes or 1
    visible_cuda_count = _visible_cuda_count(args.cuda)
    if visible_cuda_count is not None and args.gpus_per_node not in (None, visible_cuda_count):
        raise CliError(
            f"--gpus-per-node={args.gpus_per_node} conflicts with {visible_cuda_count} devices selected by --cuda"
        )
    explicit_gpus_per_node = args.gpus_per_node or visible_cuda_count
    explicit_world_size = nodes * explicit_gpus_per_node if explicit_gpus_per_node is not None else None
    output_dir = (
        Path(args.output).expanduser()
        if args.output
        else _default_output_dir(Path(args.repo), model_path=model_ref.path, runtime_path=runtime_ref.path)
    )
    if not output_dir.is_absolute():
        output_dir = Path(args.repo) / output_dir
    output_dir = output_dir.resolve()

    with tempfile.TemporaryDirectory() as tmp:
        if args.override:
            config_paths = materialize_overrides(config_paths, args.override, Path(tmp))

        loaded_configs = {
            "model": load_yaml(config_paths["model"]),
            "data": load_yaml(config_paths["data"]),
            "runtime": load_yaml(config_paths["runtime"]),
        }
        accelerate_ref = _resolve_training_accelerate(
            args, resolver, model_ref, loaded_configs["runtime"], explicit_world_size,
        )
        source_accelerate_config = load_yaml(accelerate_ref.path) if accelerate_ref is not None else None
        world_size = explicit_world_size
        if source_accelerate_config is not None:
            try:
                world_size = resolve_accelerate_launch_world_size(
                    source_accelerate_config, num_machines=nodes, num_processes=explicit_world_size,
                )
            except ValueError as exc:
                raise CliError(str(exc)) from exc
        materialized_runtime = _materialize_auto_batch(
            loaded_configs["runtime"],
            world_size=world_size,
        )
        if materialized_runtime != loaded_configs["runtime"]:
            materialized_path = Path(tmp) / f"{runtime_ref.path.stem}.resolved.yaml"
            write_yaml(materialized_path, materialized_runtime)
            config_paths["runtime"] = materialized_path
            loaded_configs["runtime"] = materialized_runtime
        validation = validate_config_bundle(
            model_config=loaded_configs["model"],
            data_config=loaded_configs["data"],
            runtime_config=loaded_configs["runtime"],
            accelerate_config=source_accelerate_config,
            repo=args.repo,
            training_yaml_sources={scope: config_paths[scope] for scope in ("model", "runtime")},
            training_from_checkpoint=True,
        )
        if validation.errors:
            details = "\n".join(
                f"  - {issue.location}: {issue.message}" for issue in validation.errors
            )
            raise CliError(f"训练配置合同不成立：\n{details}")
        checkpoint = training_checkpoint(
            args.repo, args.init or args.resume, loaded_configs["model"], loaded_configs["data"],
            resume=bool(args.resume),
        )
        gpus_per_node = world_size // nodes if world_size is not None else None

        if not args.dry_run:
            accelerate_config = materialize_accelerate_config_for_model(source_accelerate_config, loaded_configs["model"])
            persisted_paths, _ = _persist_resolved_configs(
                repo=Path(args.repo),
                output_dir=output_dir,
                configs={
                    **loaded_configs,
                    **({"accelerate": accelerate_config} if accelerate_config is not None else {}),
                },
                sources={
                    "model": model_ref.path,
                    "data": data_ref.path,
                    "runtime": runtime_ref.path,
                    "accelerate": accelerate_ref.path if accelerate_ref is not None else None,
                },
                overrides=args.override or [],
                world_size=world_size,
                init_checkpoint=checkpoint if args.init else None,
            )
            config_paths.update(persisted_paths)

        env: dict[str, object | None] = {
            "MODEL_CONFIG_FILE": config_paths["model"],
            "DATASET_CONFIG_FILE": config_paths["data"],
            "TRAIN_RUNTIME_CONFIG_FILE": config_paths["runtime"],
            "OUTPUT_DIR": output_dir,
            "INIT_CHECKPOINT": checkpoint if args.init else "",
            "RESUME_CHECKPOINT": checkpoint if args.resume else "",
            "NUM_NODES": nodes,
            "NODE_RANK": args.node_rank,
            "NUM_GPUS_PER_NODE": gpus_per_node,
            "MAIN_NODE_IP": args.main_ip,
            "MASTER_PORT": args.master_port,
            "CUDA_VISIBLE_DEVICES": args.cuda,
            "WANDB_NAME": args.wandb_name,
            "ENACTIVE_NCCL_TRANSPORT": args.nccl_transport,
            "ENACTIVE_CLI_OVERRIDES": ",".join(args.override or []) or None,
        }
        if accelerate_ref is not None:
            env["ACCELERATE_CONFIG"] = accelerate_ref.path
        if args.watchdog:
            env["RESUME_CHECKPOINT"] = ""
            env["WATCHDOG_INITIAL_RESUME_CHECKPOINT"] = checkpoint if args.resume else ""
            env["TMUX_SESSION"] = args.tmux_session
            env["TMUX_TARGET"] = args.tmux_target or f"{args.tmux_session}:{args.tmux_window_name}"
            env["TMUX_WINDOW_NAME"] = args.tmux_window_name
            if args.peer_hosts:
                env["WATCHDOG_COORDINATE_RESTART"] = "true"
                env["WATCHDOG_PEER_HOSTS"] = args.peer_hosts
                env["WATCHDOG_PEER_PROJECT_ROOT"] = args.peer_project_root or str(args.repo)
                env["WATCHDOG_PEER_OUTPUT_DIR"] = args.peer_output or args.output
            cmd = ["bash", Path(args.repo) / "scripts" / "entrypoints" / "train" / "watchdog_train.sh"]
        else:
            cmd = ["bash", Path(args.repo) / "scripts" / "entrypoints" / "train" / "train_enactive.sh"]
        return run_process(args, cmd, env=env, cwd=args.repo)


def register_fit(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("model", nargs="?", default=DEFAULT_MODEL, help=f"模型 preset/路径，默认 {DEFAULT_MODEL}")
    parser.add_argument("data", nargs="?", default=DEFAULT_DATA, help=f"数据 preset/路径，默认 {DEFAULT_DATA}")
    parser.add_argument("--model", "--model-config", dest="model_config", help="Model preset 或 YAML，优先于位置参数。")
    parser.add_argument("--data", "--data-config", dest="data_config", help="Data preset 或 YAML，优先于位置参数。")
    parser.add_argument("--accelerate", help="显式 accelerate preset/路径；不传则按检测到的 GPU 数自动选择拓扑。")
    parser.add_argument("--gpu-profile", default="balanced", choices=sorted(GPU_PROFILES), help="GPU 显存容量估计策略。")
    parser.add_argument("-o", "--output", help="训练输出目录。")
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--init", metavar="CHECKPOINT", help="从完整 Enactive 策略权重开始新训练。")
    start.add_argument("--resume", metavar="CHECKPOINT", help="从训练 checkpoint 恢复步数、优化器和模型。")
    parser.add_argument("--nodes", type=int, help="多机节点数，写入 NUM_NODES。")
    parser.add_argument("--node-rank", type=int, help="当前节点 rank，写入 NODE_RANK。")
    parser.add_argument("--gpus-per-node", type=int, help="每节点 GPU 数，写入 NUM_GPUS_PER_NODE。")
    parser.add_argument("--main-ip", help="主节点 hostname、IPv4 或 IPv6 地址，写入 MAIN_NODE_IP。")
    parser.add_argument("--master-port", type=int, help="主进程端口，写入 MASTER_PORT。")
    parser.add_argument("--cuda", help="写入 CUDA_VISIBLE_DEVICES。")
    parser.add_argument("--wandb-name", help="写入 WANDB_NAME。")
    parser.add_argument("--nccl-transport", choices=["auto", "tcp"], help="多机调试用：ENACTIVE_NCCL_TRANSPORT。")
    add_override_argument(parser)
    parser.add_argument(
        "--watchdog",
        action="store_true",
        help="走 scripts/entrypoints/train/watchdog_train.sh 守护，进程退出后自动用最新 checkpoint resume。--resume 会映射为 WATCHDOG_INITIAL_RESUME_CHECKPOINT。",
    )
    parser.add_argument(
        "--peer-hosts",
        help="watchdog 协调的对端节点（逗号分隔）。设置后自动启用 WATCHDOG_COORDINATE_RESTART=true，crash 后跨节点同步选 checkpoint。",
    )
    parser.add_argument(
        "--peer-project-root",
        help="对端节点的项目根目录，默认与本地 --repo 相同。",
    )
    parser.add_argument(
        "--peer-output",
        help="对端节点的本地 OUTPUT_DIR；未设置时默认与本地 --output 相同。",
    )
    parser.add_argument(
        "--tmux-session",
        default="run",
        help="watchdog 在该 tmux session 内拉起训练，默认 run。",
    )
    parser.add_argument(
        "--tmux-window-name",
        default="run",
        help="watchdog 在该 tmux window 名内拉起训练，默认 run。",
    )
    parser.add_argument(
        "--tmux-target",
        help="watchdog 的显式 tmux target，例如 enactive_train:ovon_h16_mix_b10_discrete；不传则由 --tmux-session 和 --tmux-window-name 组成。",
    )
    parser.set_defaults(func=train)
