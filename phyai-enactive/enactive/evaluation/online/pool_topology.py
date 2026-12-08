"""Shared policy replica and environment-worker allocation."""
from __future__ import annotations

from typing import Any

import argparse
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class PolicyServerSpec:
    rank: int
    gpu: int
    replica_index: int
    port: int
    output_dir: Path
    session_capacity: int


@dataclass(frozen=True)
class EnvWorkerSpec:
    rank: int
    local_rank: int
    gpu: int
    server_rank: int
    port: int
    output_dir: Path


def build_process_specs(
    *,
    gpus: list[int],
    workers_per_gpu: int,
    policy_servers_per_gpu: int,
    base_port: int,
    run_dir: Path,
    episode_count: int,
) -> tuple[list[PolicyServerSpec], list[EnvWorkerSpec]]:
    """Size a worker pool and distribute sessions over policy replicas."""
    if policy_servers_per_gpu <= 0:
        raise ValueError("policy_servers_per_gpu must be positive")
    slots = len(gpus) * workers_per_gpu
    worker_count = min(slots, episode_count)
    if worker_count == 0:
        return [], []

    worker_specs: list[EnvWorkerSpec] = []
    for rank in range(worker_count):
        local_rank, gpu_index = divmod(rank, len(gpus))
        gpu = gpus[gpu_index]
        replica_index = local_rank % policy_servers_per_gpu
        server_rank = gpu_index * policy_servers_per_gpu + replica_index
        worker_specs.append(
            EnvWorkerSpec(
                rank=rank,
                local_rank=local_rank,
                gpu=gpu,
                server_rank=server_rank,
                port=base_port + server_rank,
                output_dir=run_dir / f"gpu_{gpu}" / f"worker_{local_rank}",
            )
        )
    workers_by_server = Counter(spec.server_rank for spec in worker_specs)
    server_specs = []
    for server_rank in sorted(workers_by_server):
        gpu_index, replica_index = divmod(server_rank, policy_servers_per_gpu)
        gpu = gpus[gpu_index]
        server_specs.append(
            PolicyServerSpec(
                rank=server_rank,
                gpu=gpu,
                replica_index=replica_index,
                port=base_port + server_rank,
                output_dir=run_dir / f"gpu_{gpu}" / f"policy_server_{replica_index}",
                session_capacity=workers_by_server[server_rank],
            )
        )
    return server_specs, worker_specs


def server_environment(
    args: argparse.Namespace,
    spec: PolicyServerSpec,
) -> dict[str, str]:
    threads = str(args.policy_cpu_threads)
    env = os.environ.copy()
    for field in ("normalization_task", "normalization_path"):
        value = getattr(args, field, None)
        if value:
            env["ENACTIVE_SIM_" + field.upper()] = str(value)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(spec.gpu),
            "ENACTIVE_SIM_MODEL_PATH": str(Path(args.checkpoint).resolve()),
            "ENACTIVE_SIM_PROMPT_PATH": str(Path(args.prompt).resolve()),
            "ENACTIVE_SIM_CONTEXT_MIX": "none=1.0",
            "ENACTIVE_SIM_PORT": str(spec.port),
            "ENACTIVE_SIM_DEBUG_DIR": str(
                spec.output_dir / "enactive_server_snapshots"
            ),
            "ENACTIVE_SIM_SAVE_SNAPSHOTS": "1" if args.save_snapshots else "0",
            "ENACTIVE_POLICY_SESSION_CAPACITY": str(spec.session_capacity),
            "ENACTIVE_POLICY_INFERENCE_CONCURRENCY": str(args.policy_inference_concurrency),
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    return env


def dagger_server_environment(
    args: argparse.Namespace,
    spec: PolicyServerSpec,
    *,
    dagger_dir: str | None = None,
    always_set_flag: bool = True,
) -> dict[str, str]:
    env = server_environment(args, spec)
    is_dagger = getattr(args, "mode", "eval") == "dagger"
    if always_set_flag:
        env["ENACTIVE_DAGGER_COLLECT"] = "1" if is_dagger else "0"
    elif is_dagger:
        env["ENACTIVE_DAGGER_COLLECT"] = "1"
    if is_dagger and dagger_dir:
        env["ENACTIVE_DAGGER_DIR"] = dagger_dir
    return env


def base_worker_environment(
    args: argparse.Namespace,
    spec: EnvWorkerSpec,
    *,
    backend: str,
    include_client_python: bool = True,
    extra: dict[str, str] | None = None,
    pop_keys: tuple[str, ...] = (),
) -> dict[str, str]:
    env = os.environ.copy()
    for key in pop_keys:
        env.pop(key, None)
    env.update(
        {
            "ENACTIVE_CLIENT_BACKEND": backend,
            "REPO_ROOT": str(Path(args.repo).resolve()),
            "OUT": str(spec.output_dir),
            "GPU": str(spec.gpu),
            "PORT": str(spec.port),
            "TARGET": "0",
            "ENACTIVE_SIM_SAVE_SNAPSHOTS": "1" if args.save_snapshots else "0",
        }
    )
    if include_client_python:
        env["ENACTIVE_CLIENT_PYTHON"] = sys.executable
    if extra:
        env.update(extra)
    return env


def add_common_pool_args(
    parser: argparse.ArgumentParser,
    *,
    include_episode_indices: bool = True,
) -> argparse.ArgumentParser:
    from enactive.core.common.navigation_normalization import NAVIGATION_TASKS

    parser.add_argument("checkpoint")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--policy-servers-per-gpu", type=int, default=1)
    parser.add_argument("--policy-cpu-threads", type=int, default=2)
    parser.add_argument("--policy-inference-concurrency", type=int, default=1)
    parser.add_argument("--base-port", type=int, default=9998)
    parser.add_argument("--target", type=int, default=0)
    if include_episode_indices:
        parser.add_argument("--episode-indices", nargs="+", type=int)
    parser.add_argument("--resume-from", action="append", default=[])
    parser.add_argument("--save-snapshots", action="store_true")
    parser.add_argument("--normalization-task", choices=NAVIGATION_TASKS)
    parser.add_argument("--normalization-path")
    return parser


def validate_common_pool_args(
    args: argparse.Namespace,
    *,
    strict_threads: bool = False,
) -> None:
    if args.workers_per_gpu <= 0:
        raise ValueError("--workers-per-gpu must be positive")
    if args.policy_servers_per_gpu <= 0:
        raise ValueError("--policy-servers-per-gpu must be positive")
    if strict_threads:
        if args.policy_cpu_threads <= 0:
            raise ValueError("--policy-cpu-threads must be positive")
        if args.policy_inference_concurrency <= 0:
            raise ValueError("--policy-inference-concurrency must be positive")
    if not args.gpus or len(set(args.gpus)) != len(args.gpus):
        raise ValueError("--gpus must contain unique GPU ids")
    if args.target < 0:
        raise ValueError("--target must be non-negative")


def add_objectnav_pool_args(
    parser: argparse.ArgumentParser,
    *,
    eval_split_default: str = "val",
    eval_split_choices: tuple[str, ...] | None = None,
    include_env_max_steps: bool = False,
) -> argparse.ArgumentParser:
    split_kwargs: dict[str, Any] = {"default": eval_split_default}
    if eval_split_choices is not None:
        split_kwargs["choices"] = eval_split_choices
    parser.add_argument("--eval-split", **split_kwargs)
    parser.add_argument("--mode", choices=("eval", "dagger"), default="eval")
    parser.add_argument("--replay-teacher-mode", default="")
    parser.add_argument("--replay-teacher-config", default="")
    parser.add_argument("--env-seed", type=int, default=7)
    if include_env_max_steps:
        parser.add_argument("--env-max-steps", type=int)
    parser.add_argument("--action-execute-horizon", type=int, default=8)
    return parser


def run_pool_cli(
    build_parser_fn: Any,
    run_pool_fn: Any,
    *,
    validate: Any = None,
    strict_threads: bool = False,
) -> None:
    import json

    args = build_parser_fn().parse_args()
    validate_common_pool_args(args, strict_threads=strict_threads)
    if validate is not None:
        validate(args)
    print(json.dumps(run_pool_fn(args), ensure_ascii=False, indent=2))
