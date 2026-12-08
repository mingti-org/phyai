"""Run the pinned, original RLinf ManiSkill RLT recipe in an isolated source boundary.

This is a control experiment launcher, not an Enactive trainer or a learning
verdict. Use ``--dry-run`` to resolve the actual upstream entry without training.
The documented no-expert Stage2 variant is explicit in every receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timezone
from typing import Any

PIN = "db66ac56d1aa4a9c8441c4026e4212b21811970d"
RECIPES = {
    "stage1": ("examples/sft", "maniskill_rlt_stage1_sft_openpi_pi05", "examples/sft/train_vla_sft.py"),
    "stage2": ("examples/embodiment", "maniskill_rlt_stage2_ac_mlp", "examples/embodiment/train_embodied_agent.py"),
    "evaluate": ("examples/embodiment", "maniskill_rlt_stage2_ac_mlp", "evaluations/eval_embodied_agent.py"),
}
IMPORT_GUARD = """import importlib.abc, sys
class _NoEnactive(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "enactive" or fullname.startswith("enactive."):
            raise ImportError("Original RLinf control forbids Enactive runtime imports")
sys.meta_path.insert(0, _NoEnactive())
if any(n == "enactive" or n.startswith("enactive.") for n in sys.modules):
    raise SystemExit("Enactive was imported before the control import guard")
"""
COMPOSE = """import json, sys
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import rlinf
with initialize_config_dir(config_dir=sys.argv[1], version_base="1.1"):
    cfg = compose(config_name=sys.argv[2])
print(json.dumps({"config": OmegaConf.to_container(cfg, resolve=True), "rlinf_origin": rlinf.__file__,
                  "python": sys.executable, "python_version": sys.version}))
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def source_provenance(root: Path, stage: str) -> dict[str, Any]:
    """Require a clean pinned checkout, including the original entrypoints.

    The pinned RLinf checkout is the supported source boundary.  A separately
    provisioned checkout remains accepted for historical control receipts, but
    it must use the caller's repository `.venv`; it is never a second runtime
    environment.
    """
    project = Path(__file__).resolve().parents[2]
    local_source = (project / "third_party/RLinf").resolve()
    if root.is_relative_to(project) and root.resolve() != local_source:
        raise ValueError("Use the clean pinned third_party/RLinf checkout as the source boundary")

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != root or git("rev-parse", "HEAD") != PIN:
        raise ValueError(f"The original control requires RLinf commit {PIN}")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("The original RLinf checkout must be clean")
    folder, recipe, entry = RECIPES[stage]
    names = [
        entry,
        f"{folder}/config/{recipe}.yaml",
        "docs/source-en/rst_source/examples/embodied/rlt.rst",
        "rlinf/workers/actor/fsdp_rlt_ac_policy_worker.py",
        "rlinf/algorithms/rlt/route.py",
    ]
    return {
        "root": str(root),
        "commit": PIN,
        "clean": True,
        "files_sha256": {name: sha256(root / name) for name in names},
    }


def input_identity(path: Path, *, full_hash: bool) -> dict[str, Any]:
    """Record exact file identities on execution; dry-run does not read large weights."""
    if not path.exists():
        return {"path": str(path), "exists": False, "full_content_verified": False}
    if path.is_file():
        files = [path]
    else:
        files = sorted(p for p in path.rglob("*") if p.is_file())
    inventory = []
    for file in files:
        size = file.stat().st_size
        inventory.append(
            {"path": str(file), "bytes": size, "sha256": sha256(file) if full_hash or size <= 1024**2 else None}
        )
    return {"path": str(path), "exists": True, "files": inventory, "full_content_verified": full_hash}


def configure(original: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Apply declared paths, budgets, memory/storage choices, and evaluation routing."""
    cfg = json.loads(json.dumps(original))
    runner = cfg["runner"]
    runner["logger"].update(
        log_path=str(args.output / "results"),
        experiment_name=f"original_rlt_{args.stage}_{getattr(args, 'policy', None) or ''}".rstrip("_"),
        logger_backends=["tensorboard"],
    )
    runner["resume_dir"] = None  # RLT schedule counters are not fully restored by native resume.
    runner["ckpt_path"] = None
    if args.stage == "stage1":
        cfg["actor"]["model"]["model_path"] = str(args.model)
        cfg["actor"]["model"]["openpi_data"]["norm_stats_path"] = str(args.norm_stats)
        cfg["data"]["train_data_paths"] = [{"dataset_path": str(args.dataset), "weight": 1.0}]
        runner.update(max_steps=args.max_steps, save_interval=args.save_interval)
        if getattr(args, "micro_batch_size", None) is not None:
            cfg["actor"]["micro_batch_size"] = args.micro_batch_size
        if getattr(args, "paired_rng", False):
            from tools.ci.pi05_matched_rng import paired_rng_config

            cfg["actor"]["seed"] = args.actor_seed
            cfg["paired_training_rng"] = {
                "protocol": paired_rng_config(
                    initialization_seed=args.initialization_seed, training_seed=args.actor_seed
                ),
                "output": str(args.output),
            }
            if getattr(args, "deterministic_compute", False):
                from tools.ci.pi05_matched_compute import compute_contract

                cfg["paired_training_rng"]["compute"] = compute_contract(deterministic_algorithms=True)
                cfg["paired_training_rng"]["compute"]["cublas_workspace_config"] = os.environ.get(
                    "CUBLAS_WORKSPACE_CONFIG"
                )
            if getattr(args, "resume_dir", None) is not None:
                runner["resume_dir"] = str(args.resume_dir)
        return cfg
    cfg["env"]["train"]["rlt_policy_switch"]["expert_takeover"]["enable"] = False
    cfg["env"]["eval"]["rlt_policy_switch"]["expert_takeover"]["enable"] = False
    cfg["rollout"]["expert_model"] = None
    feature = cfg["rollout"]["rlt_feature_model"]
    feature["model_path"] = str(args.model)
    feature["openpi_data"]["norm_stats_path"] = str(args.norm_stats)
    if args.stage == "stage2":
        runner.update(max_epochs=args.max_epochs, save_interval=args.save_interval)
        if getattr(args, "actor_objective", "q_supervised") == "supervised_only":
            # The enabled native schedule overrides the scalar fallback. Keep
            # its BC weights and timing, while removing Q at every boundary.
            cfg["algorithm"]["q_weight"] = 0.0
            schedule = cfg["algorithm"]["actor_weight_schedule"]
            schedule["warmup_q_weight"] = 0.0
            schedule["online_q_weight"] = 0.0
        return cfg
    runner.update(task_type="embodied_eval", only_eval=True, save_interval=-1)
    cfg["cluster"]["component_placement"] = {"env,rollout": args.devices}
    cfg["algorithm"]["rlt_schedule"]["enable"] = False
    evaluation = cfg["env"]["eval"]
    evaluation.update(total_num_envs=args.eval_envs, seed=args.seed, is_eval=True)
    evaluation["video_cfg"].update(save_video=True, video_base_dir=str(args.output / "results/videos"))
    if args.policy == "P2":
        runner["ckpt_path"] = str(args.actor_checkpoint)
        # Keep the original critical-phase gate. Only the training warmup is off.
    else:
        cfg["rollout"]["model"] = feature
        feature["policy_setup"] = "panda-qpos"
        feature["openpi"]["use_rlt"] = args.policy == "P1"
        cfg["rollout"]["rlt_feature_model"] = None
        evaluation["rlt_policy_switch"]["enable"] = False
    return cfg


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="stage", required=True)
    for stage in RECIPES:
        p = sub.add_parser(stage)
        p.add_argument("--upstream-root", type=Path, required=True)
        p.add_argument(
            "--python",
            type=Path,
            required=True,
            help="Repository .venv Python executable (for example .venv/bin/python)",
        )
        p.add_argument("--output", type=Path, required=True, help="New artifact directory; never overwritten")
        p.add_argument(
            "--model", type=Path, required=True, help="Base model for Stage1/P0; native Stage1 actor otherwise"
        )
        p.add_argument("--norm-stats", type=Path, required=True)
        mode = p.add_mutually_exclusive_group(required=True)
        mode.add_argument("--dry-run", action="store_true", help="Actually resolve original entry, without training")
        mode.add_argument("--run", action="store_true", help="Execute original owner after configuration resolution")
        p.add_argument("--min-free-gib", type=float, default=0, help="Optional explicit storage floor; no deletion")
        if stage == "stage1":
            p.add_argument("--dataset", type=Path, required=True)
            p.add_argument("--max-steps", type=int, default=2000)
            p.add_argument(
                "--save-interval", type=int, default=1000, help="Storage-only override; no automatic cleanup"
            )
            p.add_argument(
                "--micro-batch-size",
                type=int,
                default=None,
                help="Explicit memory override; preserve the original global batch and default recipe when omitted",
            )
            p.add_argument(
                "--paired-rng",
                action="store_true",
                help="Opt-in original worker subclass controlling construction and first-training RNG",
            )
            p.add_argument(
                "--stem-fsdp-call-fix",
                action="store_true",
                help="Explicit corrected-reference variant: isolated pinned SigLIP source overlay "
                "calls the FP32 stem module so its FSDP owner runs; requires --paired-rng; "
                "does not modify the clean upstream checkout or clipping layout",
            )
            p.add_argument(
                "--deterministic-compute",
                action="store_true",
                help="With --paired-rng, opt into deterministic PyTorch kernels; requires explicit "
                "CUBLAS_WORKSPACE_CONFIG before process startup; default kernels are preserved",
            )
            p.add_argument(
                "--initialization-seed",
                type=int,
                help="Required with --paired-rng; must match the common initialization receipt",
            )
            p.add_argument(
                "--actor-seed", type=int, help="Required with --paired-rng; loader seed and fresh process seed + rank"
            )
            p.add_argument(
                "--resume-dir",
                type=Path,
                help="Paired Stage1 native runner checkpoint root; preserves restored RNG, requires matching contract",
            )
        elif stage == "stage2":
            p.add_argument("--max-epochs", type=int, default=5000, help="Outer runner rounds, not critic updates")
            p.add_argument("--save-interval", type=int, default=50)
            p.add_argument(
                "--actor-objective",
                choices=["q_supervised", "supervised_only"],
                default="q_supervised",
                help="Keep the original Q+supervised objective, or zero only "
                "the fallback/warmup/online Q weights while retaining supervised-weight scheduling",
            )
        else:
            p.add_argument("--policy", choices=["P0", "P1", "P2"], required=True)
            p.add_argument(
                "--actor-checkpoint", type=Path, help="P2 native full_weights.pt for the original small actor"
            )
            p.add_argument("--eval-envs", type=int, default=256)
            p.add_argument("--seed", type=int, default=2026)
            p.add_argument("--devices", default="0-0", help="Original rollout/env component placement")
    return result


def execute(args: argparse.Namespace) -> int:
    for key, value in vars(args).items():
        if isinstance(value, Path):
            # Keep the venv executable symlink: resolving it loses its environment.
            setattr(args, key, value.absolute() if key == "python" else value.resolve())
    if args.stage == "evaluate" and ((args.policy == "P2") != bool(args.actor_checkpoint)):
        raise ValueError("--actor-checkpoint is required only for P2")
    for key in ("max_steps", "max_epochs", "eval_envs"):
        if hasattr(args, key) and getattr(args, key) <= 0:
            raise ValueError(f"{key} must be positive")
    if hasattr(args, "save_interval") and args.save_interval != -1 and args.save_interval <= 0:
        raise ValueError("save_interval must be positive or -1 (disabled)")
    if args.min_free_gib < 0 or not math.isfinite(args.min_free_gib):
        raise ValueError("min-free-gib must be finite and nonnegative")
    micro_batch_size = getattr(args, "micro_batch_size", None)
    if micro_batch_size is not None and micro_batch_size <= 0:
        raise ValueError("micro-batch-size must be positive")
    paired_rng = getattr(args, "paired_rng", False)
    stem_fix = getattr(args, "stem_fsdp_call_fix", False)
    if stem_fix and not paired_rng:
        raise ValueError("--stem-fsdp-call-fix requires --paired-rng; the default original control is unchanged")
    deterministic_compute = getattr(args, "deterministic_compute", False)
    if deterministic_compute:
        from tools.ci.pi05_matched_compute import compute_contract, prepare_compute_environment

        if not paired_rng:
            raise ValueError("--deterministic-compute requires --paired-rng in the original Stage1 control")
        prepare_compute_environment(compute_contract(deterministic_algorithms=True))
    if paired_rng:
        from tools.ci.pi05_matched_rng import paired_rng_config

        paired_rng_config(initialization_seed=args.initialization_seed, training_seed=args.actor_seed)
    elif any(getattr(args, key, None) is not None for key in ("initialization_seed", "actor_seed", "resume_dir")):
        raise ValueError("initialization-seed, actor-seed and resume-dir require --paired-rng")
    provenance = source_provenance(args.upstream_root, args.stage)
    args.output.mkdir(parents=True, exist_ok=False)
    isolation = args.output / "isolation"
    isolation.mkdir()
    (isolation / "sitecustomize.py").write_text(IMPORT_GUARD)
    if paired_rng:
        for name in ("pi05_native_paired_stage1.py", "pi05_matched_rng.py", "pi05_native_rng_restore.py"):
            shutil.copy2(Path(__file__).with_name(name), isolation / name)
        if deterministic_compute:
            shutil.copy2(Path(__file__).with_name("pi05_matched_compute.py"), isolation / "pi05_matched_compute.py")
        if stem_fix:
            shutil.copy2(
                Path(__file__).with_name("pi05_native_stem_overlay.py"), isolation / "pi05_native_stem_overlay.py"
            )
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join([str(isolation), str(args.upstream_root)]),
        PYTHONNOUSERSITE="1",
        EMBODIED_PATH=str(args.upstream_root / RECIPES[args.stage][0]),
    )
    env.pop("PYTHONHOME", None)
    if deterministic_compute:
        env["MATCHED_DETERMINISTIC_COMPUTE"] = "1"
    else:
        env.pop("MATCHED_DETERMINISTIC_COMPUTE", None)
    inputs = {
        key: input_identity(getattr(args, key), full_hash=False)
        for key in ("model", "norm_stats", "dataset", "actor_checkpoint")
        if getattr(args, key, None) is not None
    }
    receipt = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "stage": args.stage,
        "policy": getattr(args, "policy", None),
        "dry_run": args.dry_run,
        "task": "ManiSkill/PegInsertionSideWideClearance-v1",
        "matched_LIBERO_control": False,
        "variant": "original recipe" if args.stage == "stage1" else "documented no-expert variant",
        "source": provenance,
        "inputs": inputs,
        "runtime_python": str(args.python),
        "environment": {k: env[k] for k in ("PYTHONPATH", "PYTHONNOUSERSITE", "EMBODIED_PATH")},
        "storage": {
            "free_bytes": shutil.disk_usage(args.output).free,
            "min_free_gib": args.min_free_gib,
            "save_interval": getattr(args, "save_interval", -1),
            "automatic_deletion": False,
        },
        "config_resolved": False,
        "process_exit_success": None,
        "runtime_admitted": False,
        "runtime_admission_scope": "Original entrypoint exit only; updates, schedule completion, checkpoint "
        "validity and task improvement require separate evidence",
        "launcher_sha256": sha256(Path(__file__).resolve()),
        "task_learning_proven": False,
        "same_task_integration_parity_proven": False,
    }
    if micro_batch_size is not None:
        receipt["variant"] = "original recipe with explicit microbatch memory override"
        receipt["memory_override"] = {"actor.micro_batch_size": micro_batch_size}
    write_json(args.output / "receipt.json", receipt)
    folder, name, entry = RECIPES[args.stage]
    composition = [str(args.python), "-s", "-c", COMPOSE, str(args.upstream_root / folder / "config"), name]
    try:
        with (args.output / "compose.log").open("w") as errors:
            raw = subprocess.check_output(composition, cwd=args.upstream_root, env=env, text=True, stderr=errors)
        original = json.loads(raw)
        if not Path(original["rlinf_origin"]).resolve().is_relative_to(args.upstream_root):
            raise ValueError("Runtime imported RLinf outside the pinned checkout")
        cfg = configure(original["config"], args)
        if paired_rng:
            receipt["variant"] = "original model/runner with explicit paired RNG worker lifecycle"
            receipt["paired_training_rng"] = cfg["paired_training_rng"]
            receipt["paired_worker_sha256"] = sha256(isolation / "pi05_native_paired_stage1.py")
            receipt["paired_rng_helper_sha256"] = sha256(isolation / "pi05_matched_rng.py")
            receipt["paired_restore_guard_sha256"] = sha256(isolation / "pi05_native_rng_restore.py")
            receipt["initial_tensor_equivalence_proven"] = False
            if deterministic_compute:
                receipt["compute_helper_sha256"] = sha256(isolation / "pi05_matched_compute.py")
                receipt["cublas_workspace_config"] = env["CUBLAS_WORKSPACE_CONFIG"]
            if stem_fix:
                from tools.ci.pi05_native_stem_overlay import VARIANT, prepare_overlay

                overlay = prepare_overlay(args.upstream_root, isolation, cfg)
                cfg["paired_training_rng"]["source_overlay"] = overlay
                receipt.update(
                    variant=VARIANT,
                    runtime_source_unmodified=False,
                    source_overlay=overlay,
                    source_overlay_helper_sha256=sha256(isolation / "pi05_native_stem_overlay.py"),
                )
        if args.stage == "stage2":
            receipt["actor_objective"] = getattr(args, "actor_objective", "q_supervised")
            receipt["actor_objective_weights"] = {
                "q_weight": cfg["algorithm"]["q_weight"],
                "bc_weight": cfg["algorithm"]["bc_weight"],
                "actor_weight_schedule": cfg["algorithm"]["actor_weight_schedule"],
            }
            if receipt["actor_objective"] == "supervised_only":
                receipt["variant"] = "documented no-expert variant with supervised-only actor objective"
        if micro_batch_size is not None:
            receipt["batching"] = {
                "original_micro_batch_size": original["config"]["actor"]["micro_batch_size"],
                "effective_micro_batch_size": cfg["actor"]["micro_batch_size"],
                "global_batch_size": cfg["actor"]["global_batch_size"],
                "accumulation": "global_batch_size / (effective_micro_batch_size * actual actor world size)",
                "bitwise_batch_equivalence_proven": False,
            }
        receipt["runtime"] = {key: original[key] for key in ("python", "python_version", "rlinf_origin")}
        # JSON is valid YAML and keeps this parent process independent of Hydra/OpenPI.
        write_json(args.output / "control.yaml", cfg)
        write_json(args.output / "original-config.json", original)
        command = [
            str(args.python),
            "-s",
            str(args.upstream_root / entry),
            "--config-path",
            str(args.output),
            "--config-name",
            "control",
        ]
        if paired_rng:
            command.insert(2, str(isolation / "pi05_native_paired_stage1.py"))
        receipt.update(
            command=command,
            resolve_command=[*command, "--cfg", "job", "--resolve"],
            config_sha256=sha256(args.output / "control.yaml"),
        )
        with (args.output / "resolved.yaml").open("w") as output, (args.output / "resolve.log").open("w") as errors:
            status = subprocess.run(
                receipt["resolve_command"], cwd=args.upstream_root, env=env, stdout=output, stderr=errors, check=False
            )
        receipt["resolve_returncode"] = status.returncode
        if status.returncode:
            return status.returncode
        receipt.update(config_resolved=True, resolved_sha256=sha256(args.output / "resolved.yaml"))
        if args.dry_run:
            return 0
        if any(not value["exists"] for value in inputs.values()):
            raise ValueError("Execution requires all model, dataset, norm and actor inputs to exist")
        if shutil.disk_usage(args.output).free < args.min_free_gib * 1024**3:
            raise ValueError("Output filesystem is below the declared storage floor")
        for key in inputs:
            inputs[key] = input_identity(getattr(args, key), full_hash=True)
        write_json(args.output / "receipt.json", receipt)
        with (args.output / "run.log").open("w") as log:
            status = subprocess.run(
                command, cwd=args.upstream_root, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        receipt.update(
            returncode=status.returncode,
            process_exit_success=status.returncode == 0,
            runtime_admitted=status.returncode == 0,
        )
        return status.returncode
    except Exception as error:
        receipt["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        receipt["artifacts_sha256"] = {
            name: sha256(args.output / name)
            for name in (
                "control.yaml",
                "original-config.json",
                "resolved.yaml",
                "compose.log",
                "resolve.log",
                "run.log",
                "isolation/sitecustomize.py",
                "isolation/pi05_native_paired_stage1.py",
                "isolation/pi05_matched_rng.py",
                "isolation/pi05_native_rng_restore.py",
                "isolation/pi05_native_stem_overlay.py",
                "isolation/stem-overlay/siglip.py",
                "isolation/stem-overlay/siglip.patch",
                "isolation/stem-overlay/contract.json",
            )
            if (args.output / name).is_file()
        }
        write_json(args.output / "receipt.json", receipt)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    code = execute(args)
    print(json.dumps({"receipt": str(args.output / "receipt.json"), "exit_code": code, "task_learning_proven": False}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
