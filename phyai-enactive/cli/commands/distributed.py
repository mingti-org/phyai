from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ..core.config import load_yaml
from ..core.errors import CliError
from ..core.output import emit, table
from ..core.presets import PresetResolver
from enactive.core.config.accelerate_materialization import (
    DEFAULT_ACCELERATE_BACKEND,
    preferred_accelerate_backend_for_training,
    resolve_accelerate_launch_world_size,
)
from enactive.training.sft.batch_contract import (
    AUTO_PER_DEVICE_BATCH_SIZE,
    derive_per_device_train_batch_size,
)
from enactive.training.sft.cli_config import training_runtime_sections


def _runtime_batch_grad(config: dict[str, Any], *, world_size: int) -> tuple[int, int]:
    sections = training_runtime_sections(config)
    training = sections.get("training", {})
    runtime = sections.get("runtime", {})
    grad = training.get("gradient_accumulation_steps", 1)
    if type(grad) is not int or grad < 1:
        raise ValueError("training.gradient_accumulation_steps must be a positive integer")
    raw_batch = training.get("per_device_train_batch_size", 1)
    if isinstance(raw_batch, str) and raw_batch.strip().lower() == AUTO_PER_DEVICE_BATCH_SIZE:
        expected = runtime.get("expected_global_batch_size")
        if type(expected) is not int or expected < 1:
            raise ValueError(
                "runtime.expected_global_batch_size must be a positive integer when per-device batch is auto"
            )
        batch = derive_per_device_train_batch_size(
            expected_global_batch_size=expected,
            world_size=world_size,
            gradient_accumulation_steps=grad,
        )
    else:
        if type(raw_batch) is not int or raw_batch < 1:
            raise ValueError("training.per_device_train_batch_size must be a positive integer or 'auto'")
        batch = raw_batch
    return batch, grad


def plan(args) -> int:
    if args.nodes < 1:
        raise CliError(f"--nodes must be positive; got {args.nodes}")
    if args.gpus_per_node < 1:
        raise CliError(f"--gpus-per-node must be positive; got {args.gpus_per_node}")
    resolver = PresetResolver(args.repo)
    runtime = resolver.resolve("runtime", args.runtime)
    runtime_payload = load_yaml(runtime.path)
    total = args.nodes * args.gpus_per_node
    try:
        batch, grad = _runtime_batch_grad(runtime_payload, world_size=total)
    except ValueError as exc:
        raise CliError(f"{runtime.path}: {exc}") from exc
    default_accel_alias = None
    preferred_backend = preferred_accelerate_backend_for_training(runtime_payload)
    if preferred_backend != DEFAULT_ACCELERATE_BACKEND:
        default_accel_alias = f"{preferred_backend}-g{total}"
        entry = (resolver.load("accelerate").get("entries") or {}).get(default_accel_alias)
        default_accel = (
            (Path(args.repo) / str(entry["path"])).resolve()
            if entry is not None
            else Path(args.repo) / "scripts/configs/runtime/accelerate" / f"missing_{default_accel_alias}.yaml"
        )
    else:
        node_tag = "_multinode" if args.nodes > 1 else ""
        default_accel = (
            Path(args.repo)
            / "scripts"
            / "configs"
            / "runtime"
            / "accelerate"
            / f"ds_zero2_g{total}{node_tag}.yaml"
        )
    topology_exists = default_accel.is_file()
    if topology_exists:
        try:
            resolve_accelerate_launch_world_size(
                load_yaml(default_accel), num_machines=args.nodes, num_processes=total,
            )
        except ValueError as exc:
            raise CliError(f"{default_accel}: {exc}") from exc
    payload: dict[str, Any] = {
        "runtime": runtime.path,
        "nodes": args.nodes,
        "gpus_per_node": args.gpus_per_node,
        "total_processes": total,
        "per_device_train_batch_size": batch,
        "gradient_accumulation_steps": grad,
        "global_batch_size": total * batch * grad,
        "default_accelerate_config": default_accel,
        "default_accelerate_preset": default_accel_alias,
        "default_accelerate_config_exists": topology_exists,
    }
    emit(
        args,
        payload,
        table(("key", "value"), payload.items()),
    )
    return 0 if topology_exists or args.allow_missing else 1


def env(args) -> int:
    keys = args.keys or [
        "CUDA_VISIBLE_DEVICES",
        "NUM_NODES",
        "NODE_RANK",
        "NUM_GPUS_PER_NODE",
        "MAIN_NODE_IP",
        "MASTER_PORT",
        "ENACTIVE_PREFLIGHT_PORT",
        "NCCL_SOCKET_IFNAME",
        "GLOO_SOCKET_IFNAME",
        "NCCL_IB_HCA",
        "NCCL_IB_DISABLE",
        "ENACTIVE_NCCL_TRANSPORT",
        "ENACTIVE_NCCL_RDMA_SUMMARY",
    ]
    payload = {key: os.environ.get(key, "") for key in keys}
    emit(args, payload, table(("env", "value"), payload.items()))
    return 0


def check_accelerate(args) -> int:
    path = shutil.which("accelerate") or str(Path(args.repo) / ".venv/bin/accelerate")
    exists = bool(path and Path(path).exists()) if path.startswith("/") else bool(path)
    payload = {"path": path, "exists": exists}
    if args.version and exists:
        completed = subprocess.run([path, "version"], cwd=args.repo, check=False, text=True, capture_output=True)
        payload["returncode"] = completed.returncode
        payload["stdout"] = completed.stdout.strip()
        payload["stderr"] = completed.stderr.strip()
    emit(args, payload, table(("key", "value"), payload.items()))
    return 0 if exists else 1


def check_nccl(args) -> int:
    commands = {
        "nvidia-smi": shutil.which("nvidia-smi"),
        "ibstat": shutil.which("ibstat"),
        "ip": shutil.which("ip"),
    }
    payload = {"commands": commands}
    rows = [(name, path or "<missing>") for name, path in commands.items()]
    emit(args, payload, table(("command", "path"), rows))
    return 0


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="distributed_command", required=True)

    p_plan = sub.add_parser("plan", help="根据 runtime 计算进程数、全局 batch 和默认 accelerate config。")
    p_plan.add_argument("--runtime", default="mix-vlnbpe")
    p_plan.add_argument("--nodes", type=int, default=1)
    p_plan.add_argument("--gpus-per-node", type=int, default=8)
    p_plan.add_argument("--allow-missing", action="store_true", help="默认 accelerate config 缺失时仍返回 0。")
    p_plan.set_defaults(func=plan)

    p_env = sub.add_parser("env", help="打印分布式相关环境变量。")
    p_env.add_argument("keys", nargs="*")
    p_env.set_defaults(func=env)

    p_acc = sub.add_parser("check-accelerate", help="检查 accelerate 命令是否可用。")
    p_acc.add_argument("--version", action="store_true")
    p_acc.set_defaults(func=check_accelerate)

    p_nccl = sub.add_parser("check-nccl", help="检查 NCCL/IB 常用命令是否存在。")
    p_nccl.set_defaults(func=check_nccl)
