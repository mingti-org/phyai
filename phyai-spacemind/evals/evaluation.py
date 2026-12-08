"""Describe one multi-suite evaluation alongside its native sweep outputs."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "status"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--state", default="queued")
    parser.add_argument("--model", default=os.environ.get("SPACEMIND_MODEL_ID", ""))
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        if (args.out / "evaluation.json").exists():
            parser.error("evaluation already exists; choose a new output directory")
        from adapters.libero.adapter import LiberoAdapter, use_repo_libero
        from src.core.mission.runner import MISSION_BUDGET_S

        use_repo_libero()
        from libero.libero import benchmark

        episodes = []
        seeds = [int(s) for s in args.seeds.split(",")]
        for suite in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]:
            tasks = benchmark.get_benchmark_dict()[suite]()
            for index in range(tasks.n_tasks):
                for seed in seeds:
                    name = f"{suite}/task{index}_seed{seed}"
                    episodes.append(
                        {
                            "suite": suite,
                            "task_number": index,
                            "seed": seed,
                            "language": tasks.get_task(index).language,
                            "recording": name,
                            "result": name + ".json",
                        }
                    )
        save(
            args.out / "evaluation.json",
            {
                "name": f"LIBERO 四套件 · 每任务 {len(seeds)} 次",
                "model": args.model,
                "model_revision": os.environ.get("SPACEMIND_MODEL_REVISION"),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "code_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                "budget_s": MISSION_BUDGET_S,
                "jobs": 4,
                "seeds": seeds,
                "evaluation": {
                    "mode": "spacemind_native",
                    "env_horizon": LiberoAdapter.EPISODE_HORIZON,
                    "initial_settle_steps": 32,
                    "wall_timeout_s": MISSION_BUDGET_S,
                    "subprocess_timeout_s": None,
                },
                "protocol": f"32 步初始化，环境 horizon 300,000 步，任务预算 {MISSION_BUDGET_S:g} 秒；成功后停止，无外层进程超时。每任务 {len(seeds)} 次，四任务并发。",
                "episodes": episodes,
            },
        )
    save(
        args.out / "evaluation-status.json",
        {
            "state": args.state,
            "job_id": args.job_id,
            "node": os.environ.get("SLURMD_NODENAME"),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
    )


if __name__ == "__main__":
    main()
