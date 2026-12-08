"""Multi-GPU EVTBench dynamic evaluation pool."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

from enactive.evaluation.online import pool_topology

def server_environment(args: argparse.Namespace, spec: pool_topology.PolicyServerSpec) -> dict[str, str]:
    env = pool_topology.server_environment(args, spec)
    if env.get("ENACTIVE_DAGGER_COLLECT") == "1":
        env.setdefault("ENACTIVE_DAGGER_DIR", "dagger_samples")
    return env


def worker_environment(args: argparse.Namespace, spec: pool_topology.EnvWorkerSpec) -> dict[str, str]:
    extra: dict[str, str] = {
        "EVTBENCH_ROOT": str(args.evtbench_root),
        "EVTBENCH_PYTHON": str(args.evtbench_python),
        "EVTBENCH_CONFIG": args.suite,
        "EVTBENCH_DATASET_SPLIT": args.dataset_split,
        "EVTBENCH_NUM_EPISODES": "-1",
    }
    if args.action_execute_horizon is not None:
        extra["EVTBENCH_ACTION_EXECUTE_HORIZON"] = str(args.action_execute_horizon)
    replay_teacher_mode = str(getattr(args, "replay_teacher_mode", "") or "").strip()
    if replay_teacher_mode:
        extra.update(
            {
                "EVTBENCH_REPLAY_TEACHER_MODE": replay_teacher_mode,
                "EVTBENCH_REPLAY_TEACHER_CONFIG": str(getattr(args, "replay_teacher_config")),
                "EVTBENCH_REPLAY_TEACHER_CONFIG_SHA256": str(getattr(args, "replay_teacher_config_sha256")),
            }
        )
    camera_profile = str(getattr(args, "camera_profile", "") or "").strip()
    if camera_profile:
        extra["EVTBENCH_CAMERA_PROFILE"] = str(Path(camera_profile).resolve())
    return pool_topology.base_worker_environment(args, spec, backend="evtbench", extra=extra)


def run_pool(args: argparse.Namespace) -> dict[str, Any]:
    from enactive.evaluation.online.dynamic_evaluation import run_evtbench

    return run_evtbench(args, sys.modules[__name__])


def build_parser() -> argparse.ArgumentParser:
    p = pool_topology.add_common_pool_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--suite", choices=("stt", "dt", "at"), required=True)
    p.add_argument("--dataset-split", choices=("train", "val"), default="val")
    p.add_argument("--evtbench-root", required=True)
    p.add_argument("--evtbench-python", required=True)
    p.add_argument("--camera-profile")
    p.add_argument("--action-execute-horizon", type=int, default=None)
    p.add_argument("--replay-teacher-mode", default="")
    p.add_argument("--replay-teacher-config")
    p.add_argument("--replay-teacher-config-sha256", default="")
    return p


def _validate_args(args: argparse.Namespace) -> None:
    if args.action_execute_horizon is not None and args.action_execute_horizon <= 0:
        raise ValueError("--action-execute-horizon must be positive")
    replay_values = (
        bool(args.replay_teacher_mode),
        bool(args.replay_teacher_config),
        bool(args.replay_teacher_config_sha256),
    )
    if any(replay_values) and not all(replay_values):
        raise ValueError("EVTBench replay teacher mode, config, and config SHA-256 must be set together")
    if args.replay_teacher_mode and args.replay_teacher_mode != "evtbench_pose_replay":
        raise ValueError("unsupported EVTBench replay teacher mode")
    if args.episode_indices and (
        len(set(args.episode_indices)) != len(args.episode_indices) or min(args.episode_indices) < 0
    ):
        raise ValueError("--episode-indices must contain unique non-negative indices")


def main() -> None:
    pool_topology.run_pool_cli(build_parser, run_pool, validate=_validate_args, strict_threads=True)


if __name__ == "__main__":
    main()


__all__ = ["run_pool"]
