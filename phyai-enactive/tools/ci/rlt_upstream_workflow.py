"""Verify the ManiSkill RLT golden chain or run a standalone diagnostic stage."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from typing import Any


TASK = "ManiSkill/PegInsertionSideWideClearance-v1"
COMPLETE_SCHEMA = "enactive.rlt.complete.v1"


def _string(values: dict, name: str) -> str:
    value = values.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be an explicit nonempty string")
    return value


def command(spec: dict, *, arm: str, stage: str, output: Path, dry_run: bool) -> list[str]:
    if arm not in {"original", "enactive"} or stage not in {"stage1", "stage2", "evaluate"}:
        raise ValueError("Unknown RLT workflow arm or stage")
    values = spec[arm]
    if arm == "enactive" and {"libero_root", "libero_python", "sft_output", "upstream_control_report"}.intersection(
        values
    ):
        raise ValueError("Legacy LIBERO workflow assets are not a matched ManiSkill spec")
    if stage == "evaluate" and spec["original"].get("policy") in {"P0", "P1"}:
        original = spec["original"]
        seed = original.get("evaluation_noise_seed")
        if type(seed) is not int:
            raise ValueError("original.evaluation_noise_seed must be an explicit integer")
        if arm == "original":
            model = _string(values, "base_model" if original["policy"] == "P0" else "feature_model")
        else:
            model = _string(values, "checkpoint" if original["policy"] == "P0" else "feature_checkpoint")
        return [
            _string(original, "python"),
            "-m",
            "tools.ci.pi05_maniskill_eval",
            "--original-receipt",
            _string(original, "evaluation_control_receipt"),
            "--arm",
            arm,
            "--policy",
            original["policy"],
            "--checkpoint",
            model,
            "--noise-seed",
            str(seed),
            "--output",
            str(output),
        ] + (["--dry-run"] if dry_run else [])
    if arm == "original":
        names = ["upstream_root", "python", "norm_stats"]
        argv = [
            _string(values, "python"),
            "-m",
            "tools.ci.rlt_upstream_control",
            stage,
            "--output",
            str(output),
            "--dry-run" if dry_run else "--run",
        ]
        if stage == "stage1":
            names += ["dataset"]
            model = values["base_model"]
        elif stage == "stage2":
            model = values["feature_model"]
        else:
            policy = values["policy"]
            model = values["base_model" if policy == "P0" else "feature_model"]
            names += ["policy"]
            if policy == "P2":
                names += ["actor_checkpoint"]
        argv += ["--model", str(model)]
    else:
        if stage == "evaluate":
            raise ValueError("Enactive ManiSkill P2 evaluation is not yet supported; training is not evaluation")
        python = _string(values, "python")
        if stage == "stage1":
            argv = [
                python,
                "-m",
                "tools.ci.pi05_maniskill_stage1",
                "--output",
                str(output),
                "--upstream-root",
                _string(spec["original"], "upstream_root"),
            ]
            for flag, name in (
                ("config", "stage1_config"),
                ("checkpoint", "checkpoint"),
                ("reference-dir", "reference_dir"),
                ("provenance", "pretrained_provenance"),
                ("provenance-sha256", "pretrained_provenance_sha256"),
            ):
                argv += ["--" + flag, _string(values, name)]
            return argv + (["--dry-run"] if dry_run else [])
        for name in ("stage2_control_receipt", "feature_checkpoint", "compute_precision", "parameter_precision"):
            _string(values, name)
        return [
            python,
            "-m",
            "cli",
            "train",
            "plan" if dry_run else "--config",
            str(output / "stage2.yaml"),
            "--python",
            python,
            "--generated-dir",
            str(output / "generated"),
        ]
    for name in names:
        argv += ["--" + name.replace("_", "-"), _string(values, name)]
    return argv


def prepare_stage2(spec: dict, output: Path) -> dict:
    """Inherit the recorded native recipe; change only registration, feature and outputs."""
    import yaml
    from tools.ci.rlt_upstream_control import PIN, sha256

    values = spec["enactive"]
    if values.get("compute_precision") != "checkpoint" or values.get("parameter_precision") != "auto":
        raise ValueError(
            "Matched Stage 2 requires compute_precision=checkpoint and parameter_precision=auto; "
            "explicit global casts are not checkpoint-selective execution"
        )
    receipt_path = Path(_string(values, "stage2_control_receipt")).resolve()
    receipt = json.loads(receipt_path.read_text())
    native_path = receipt_path.parent / "resolved.yaml"
    if (
        receipt.get("stage") != "stage2"
        or receipt.get("task") != TASK
        or receipt.get("config_resolved") is not True
        or receipt.get("source", {}).get("commit") != PIN
        or receipt.get("source", {}).get("clean") is not True
    ):
        raise ValueError("Stage 2 requires a resolved, clean pinned original ManiSkill control receipt")
    if receipt.get("resolved_sha256") != sha256(native_path):
        raise ValueError("Original Stage 2 resolved configuration digest differs")
    cfg = yaml.safe_load(native_path.read_text())
    for side in ("train", "eval"):
        env = cfg["env"][side]
        if env["init_params"]["id"] != TASK.split("/")[1] or env.get("env_type") != "maniskill_rlt":
            raise ValueError("Both environment splits must use the matched ManiSkill task")
    if cfg["runner"].get("only_eval") or cfg["runner"].get("resume_dir"):
        raise ValueError("Stage 2 requires a fresh native training recipe")
    cfg["algorithm"]["name"] = "rlt_ac"
    cfg["env"]["backend"] = "maniskill"
    # The control weights are part of its original receipt. The Enactive input
    # derives its rollout feature path from model.model_path during planning.
    cfg["rollout"]["rlt_feature_model"].pop("model_path", None)
    cfg["model"] = {
        "model_path": _string(values, "feature_checkpoint"),
        **{key: _string(values, key) for key in ("compute_precision", "parameter_precision")},
        "compute_contract": "checkpoint_selective_no_autocast",
    }
    if "model_config" in values:
        cfg["model"]["config"] = values["model_config"]
    for key in ("initialization", "float32_matmul_precision", "mha_fastpath_enabled"):
        if key in values:
            cfg["model"][key] = values[key]
    cfg["training"] = {"output_dir": str(output / "results"), "experiment_name": "matched_enactive_stage2"}
    cfg["runner"]["logger"].update(
        log_path=cfg["training"]["output_dir"], experiment_name=cfg["training"]["experiment_name"]
    )
    if cfg["runner"].get("per_worker_log_path"):
        cfg["runner"]["per_worker_log_path"] = str(output / "worker-logs")
    for side in ("train", "eval"):
        cfg["env"][side]["video_cfg"]["video_base_dir"] = str(output / "results" / f"{side}-videos")
    # The following public CLI invocation validates checkpoint/model/objective
    # contracts in the selected RL runtime, before creating any workers.
    output.mkdir(parents=True, exist_ok=False)
    path = output / "stage2.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    preparation = {
        "task": TASK,
        "original_receipt": str(receipt_path),
        "original_receipt_sha256": sha256(receipt_path),
        "original_config_sha256": sha256(native_path),
        "config_sha256": sha256(path),
        "task_learning_proven": False,
        "same_task_integration_parity_proven": False,
        "scope": "Native recipe inherited; feature equivalence, GPU updates and learning remain separate gates",
    }
    (output / "preparation.json").write_text(json.dumps(preparation, indent=2) + "\n")
    return preparation


def _execute_stage(spec: dict, *, arm: str, stage: str, output: Path, dry_run: bool) -> dict[str, Any]:
    """Execute one existing stage owner and persist its lifecycle receipt."""
    if output.exists():
        raise FileExistsError(f"Workflow output must be a new directory: {output}")
    argv = command(spec, arm=arm, stage=stage, output=output, dry_run=dry_run)
    env = os.environ.copy()
    env["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
    if arm == "enactive" or (stage == "evaluate" and spec["original"].get("policy") in {"P0", "P1"}):
        project = Path(__file__).resolve().parents[2]
        root = project / "third_party/RLinf"
        if stage in {"stage1", "evaluate"}:
            root = Path(_string(spec["original"], "upstream_root")).resolve()
        env.update(
            PYTHONPATH=os.pathsep.join((str(project), str(root))),
            RLINF_CODE_WORKING_DIR="0",
            PYTHONNOUSERSITE="1",
        )
        if stage == "stage2":
            prepare_stage2(spec, output)
    report: dict[str, Any] = {
        "command": argv,
        "task": TASK,
        "arm": arm,
        "stage": stage,
        "dry_run": dry_run,
        "task_learning_proven": False,
        "same_task_integration_parity_proven": False,
    }
    print(json.dumps(report), flush=True)
    status = subprocess.run(argv, env=env, check=False)
    report["process_exit_code"] = status.returncode
    if output.is_dir():
        (output / "workflow.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def verify_stage2_only(spec: dict, *, output: Path) -> dict[str, Any]:
    """Verify a frozen Stage 2 pair without retraining Stage 1 or Stage 2.

    This is the path for the long-running continuous experiment: Stage 1 is
    already frozen and the two instrumented Stage 2 arms have their own
    immutable outputs.  The command only validates evidence and writes a new
    workflow receipt; it never launches a trainer.
    """
    if output.exists():
        raise FileExistsError(f"Stage 2 verification output must be a new directory: {output}")
    output.mkdir(parents=True)
    result: dict[str, Any] = {
        "schema": COMPLETE_SCHEMA,
        "status": "running",
        "dry_run": False,
        "stage2_only": True,
        "scope": "frozen_stage2_evidence",
        "task": TASK,
        "stage1_handoff_passed": False,
        "stage1_alignment_passed": False,
        "stage2_execution_passed": False,
        "stage2_alignment_passed": False,
        "alignment_proven": False,
        "task_learning_proven": False,
        "same_task_integration_parity_proven": False,
    }
    try:
        from tools.ci.rlt_stage2_alignment import verify_alignment

        verified = verify_alignment(spec)
        result.update(
            status="completed",
            stage2_execution_passed=True,
            stage2_alignment_passed=True,
            alignment_proven=True,
            stage2_alignment=verified,
            passed=True,
        )
    except Exception as error:
        result.update(status="failed", passed=False, error=f"{type(error).__name__}: {error}")
    with (output / "complete.json").open("x", encoding="utf-8") as report:
        json.dump(result, report, indent=2)
        report.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("original", "enactive"))
    parser.add_argument("--stage", choices=("stage1", "stage2", "evaluate"))
    parser.add_argument("--dry-run", action="store_true", help="Plan a standalone stage without training")
    parser.add_argument(
        "--verify-stage2",
        action="store_true",
        help="Verify a frozen Stage 2 pair using the evidence spec",
    )
    args = parser.parse_args()
    spec, output = json.loads(args.spec.read_text()), args.output.resolve()
    if bool(args.arm) != bool(args.stage):
        parser.error("--arm and --stage must be supplied together")
    if args.verify_stage2 and args.arm:
        parser.error("--verify-stage2 cannot be combined with training options")
    if args.dry_run and not args.arm:
        parser.error("--dry-run is only supported for a standalone stage")
    if args.arm:
        report = _execute_stage(spec, arm=args.arm, stage=args.stage, output=output, dry_run=args.dry_run)
        raise SystemExit(report["process_exit_code"])
    if args.verify_stage2:
        result = verify_stage2_only(spec, output=output)
    else:
        from tools.ci.rlt_golden import verify_chain

        result = verify_chain(spec, output)
    print(
        json.dumps({"passed": result["passed"], "error": result.get("error"), "receipt": str(output / "complete.json")})
    )
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
