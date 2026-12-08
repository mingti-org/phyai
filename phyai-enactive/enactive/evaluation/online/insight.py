"""Managed INSIGHT evaluation through the shared policy/worker supervisor."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from enactive.runtime.client.policy import episode_end_event_id
from enactive.core.common.navigation_normalization import NAVIGATION_TASKS
from enactive.evaluation.online import pool_topology
from enactive.evaluation.online.dynamic_evaluation import execute_evaluation, make_tasks
from enactive.evaluation.online.dynamic_pool import check_resume_paths
from enactive.evaluation.online.insight_results import merge_insight_results, validate_insight
from enactive.evaluation.online.insight_runner import add_selection_args


def native_environment(args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(args.repo), str(args.insight_root / "src"), env.get("PYTHONPATH", "")))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def server_environment(args, spec):
    return pool_topology.server_environment(args, spec)


def worker_environment(args, spec):
    env = native_environment(args)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(REPO_ROOT=str(args.repo), INSIGHT_ROOT=str(args.insight_root),
               INSIGHT_PYTHON=str(args.insight_python), GPU=str(spec.gpu), PORT=str(spec.port),
               MODEL=str(Path(args.checkpoint).resolve()),
               ENACTIVE_SIM_SAVE_SNAPSHOTS="1" if args.save_snapshots else "0")
    return env


def run_insight(args):
    from enactive.runtime.inference.navigation.high_policy.config import HighPolicyConfig
    if (os.environ.get("ENACTIVE_DAGGER_COLLECT", "0").lower() in {"1", "true", "yes", "on"}
            or os.environ.get("ENACTIVE_SIM_LOW_POLICY_MODE", "model").strip().lower() != "model"
            or HighPolicyConfig.from_env().mode != "off"):
        raise ValueError("INSIGHT requires high=off, low=model and ordinary evaluation (no DAgger)")
    check_resume_paths(args.output, args.resume_from)
    args.repo = Path(args.repo).resolve()
    args.insight_root = (args.repo / args.insight_root).resolve()
    args.insight_python = Path(args.insight_python).absolute()
    args.insight_config = str(Path(args.insight_config).resolve())
    if not args.gpus or len(set(args.gpus)) != len(args.gpus) or any(gpu < 0 for gpu in args.gpus):
        raise ValueError("gpus must be unique nonnegative physical device indices")
    for field in ("workers_per_gpu", "policy_servers_per_gpu", "policy_cpu_threads", "policy_inference_concurrency"):
        if getattr(args, field) <= 0:
            raise ValueError(f"{field} must be positive")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "catalog_probes" / f"{uuid.uuid4().hex}.json"
    prefix = [str(args.insight_python), "-m", "enactive.evaluation.online.insight_runner"]
    with (output / "catalog.log").open("a") as log:
        subprocess.run([*prefix, "catalog", "--insight-root", str(args.insight_root),
                        "--insight-config", args.insight_config, "--scene-datasets", args.scene_datasets,
                        "--ids", args.ids, "--target", str(args.target), "--out", str(destination)],
                       cwd=args.repo, env=native_environment(args), stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=300)
    catalog = json.loads(destination.read_text())
    tasks = make_tasks(catalog, catalog["episodes"], "insight")

    def merge(paths, state=None):
        rows = merge_insight_results(paths, output, tasks=tasks)
        if rows:
            with (output / "summarize.log").open("a") as log:
                subprocess.run([*prefix, "summarize", "--out", str(output)], cwd=args.repo,
                               env=native_environment(args), stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=120)
        return rows

    return execute_evaluation(args, backend="insight", catalog=catalog, episodes=catalog["episodes"],
                              pool=sys.modules[__name__], extra_contract={
                                  "insight_action_execution": "delta_xy_joint_clip_reinfer_v1"},
                              merge=merge, validate_result=validate_insight, session_end_event_id=episode_end_event_id)


def add_pool_args(parser):
    parser.add_argument("checkpoint")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", "--output", dest="output", required=True)
    parser.add_argument("--insight-root", type=Path, default=Path("benchmarks/Light-INSIGHT-Bench"))
    parser.add_argument("--insight-python", required=True)
    add_selection_args(parser)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--policy-servers-per-gpu", type=int, default=1)
    parser.add_argument("--policy-cpu-threads", type=int, default=2)
    parser.add_argument("--policy-inference-concurrency", type=int, default=1)
    parser.add_argument("--base-port", type=int, default=9998)
    parser.add_argument("--resume-from", action="append", default=[])
    parser.add_argument("--save-snapshots", action="store_true")
    parser.add_argument("--normalization-task", choices=NAVIGATION_TASKS)
    parser.add_argument("--normalization-path")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    add_pool_args(parser)
    run_insight(parser.parse_args())


if __name__ == "__main__":
    main()
