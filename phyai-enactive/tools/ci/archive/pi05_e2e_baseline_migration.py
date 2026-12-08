"""Audit the historical 2026-10-23 LIBERO first-canonical-reset baseline migration.

This CPU-only audit reuses completed training, never relabels it as new training,
and requires a second completed training run before writing a verified fixture.
It is not a general baseline updater or part of the matched ManiSkill workflow.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

from tools.ci.pi05_e2e import (
    RECIPES,
    check_baseline,
    check_control_training,
    check_learning,
    check_task_learning,
    checkpoint_digest,
    config_digests,
    numerical_signature,
    verify_sample_order,
)
from tools.ci.pi05_e2e_evaluation import compare_evaluations

SCHEMA = "enactive.pi05-baseline-migration.v1"
CI_ROOT = Path(__file__).resolve().parents[1]
HANDLER = "enactive/runtime/inference/manipulation/handler.py"
RESET_FIX = (
    "            # Stateless requests may have consumed randomness since the last\n"
    "            # reset. Honor the new episode's reset before its first inference.\n"
    "            self._reset_locked(release_session=False)\n"
)
STAGES = [
    "random-initialization",
    "validate-initializer",
    "train-full",
    "train-prefix",
    "train-resume",
    "compare-training",
    "train-zero-lr",
    "probe-learning",
    "validate-initial",
    "evaluate-initial",
    "validate-full",
    "evaluate-full",
    "validate-resumed",
    "evaluate-resumed",
]
SCOPE = "Corrected-runtime validation of independently completed training; not fresh training on corrected source"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def source_files(root: Path) -> tuple[dict[str, str], str]:
    manifest = read(root / "source-manifest.json")
    files = manifest["files"]
    for name, expected in files.items():
        path = root / name
        require(path.resolve().is_relative_to(root.resolve()), "Source path escapes snapshot")
        require(sha(path) == expected, f"Source file changed: {name}")
    digest = hashlib.sha256()
    for directory in ("cli", "enactive", "scripts", "tools"):
        for path in sorted((root / directory).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".yaml", ".yml"}:
                name = path.relative_to(root).as_posix()
                require(name in files, f"Unmanifested source: {name}")
                digest.update(name.encode() + b"\0" + path.read_bytes())
    return files, digest.hexdigest()


def verify_source_change(before: Path, after: Path) -> tuple[str, str]:
    old, old_digest = source_files(before)
    new, new_digest = source_files(after)
    changed = {name for name in old.keys() | new.keys() if old.get(name) != new.get(name)}
    require(HANDLER in changed, "Missing reviewed reset fix")
    fixture = "tools/ci/fixtures/pi05_e2e/learning-baseline.json"
    # A verified training snapshot can carry its old measured JSON fixture.
    # Removing that non-executable fixture from an eval-only snapshot is harmless.
    allowed = {HANDLER} | ({fixture} if fixture in old and fixture not in new else set())
    for name in changed - allowed:
        require(
            (name.startswith("docs/") and name.endswith(".md"))
            or (name.startswith("tools/ci/test_") and name.endswith(".py")),
            f"Migration changes training or another runtime: {name}",
        )
    fixed = (after / HANDLER).read_text()
    require(
        fixed.count(RESET_FIX) == 1 and fixed.replace(RESET_FIX, "", 1) == (before / HANDLER).read_text(),
        "Only the reviewed first-canonical-reset fix is supported",
    )
    # Acceptance code must be the same owner implementation used by the receipts.
    for name in ("pi05_e2e.py", "pi05_e2e_evaluation.py", "pi05_e2e_training.py"):
        require(sha(CI_ROOT / name) == new[f"tools/ci/{name}"], f"Acceptance implementation changed: {name}")
    return old_digest, new_digest


def validate_training_report(report: dict[str, Any], root: Path) -> None:
    require(
        report.get("schema") == "enactive.pi05-e2e.v2" and report.get("passed") is True, "Incomplete training report"
    )
    require(
        report.get("recipe") == "learning" and report.get("initialization") == "random",
        "Migration requires formal random learning training",
    )
    require(report["recipe_settings"] == RECIPES["learning"], "Training recipe changed")
    require(
        [stage["name"] for stage in report["stages"]] == STAGES
        and all(stage.get("returncode") == 0 for stage in report["stages"]),
        "Incomplete fourteen-stage chain",
    )
    for name in ("training", "learning", "evaluation"):
        require(report[name].get("passed") is True, f"Failed original {name} gate")
    require(report["task_learning"].get("proven") is True, "Original task learning failed")
    initialization = read(root / "random-initializer/initialization.json")
    require(
        initialization == report["random_initialization"]
        and initialization["pretrained_parameters_loaded"] == 0
        and initialization["seed"] == report["seed"],
        "Random initialization lineage changed",
    )
    # Distinct output directories alone cannot turn copied logs into independent training.
    for name, directory in (
        ("train-full", "full"),
        ("train-prefix", "prefix"),
        ("train-resume", "resumed"),
        ("train-zero-lr", "zero-lr"),
    ):
        stage = next(item for item in report["stages"] if item["name"] == name)
        command = stage["command"]
        require(
            Path(command[command.index("--output") + 1]).resolve() == (root / directory).resolve(),
            "Training stage does not belong to this run",
        )
        require(stage["started"] > 0 and stage["seconds"] > 0, "Missing execution identity")
    require(config_digests(root) == report["config_sha256"], "Training configuration changed")


def verify_native_artifacts(root: Path, evaluation: dict[str, Any]) -> None:
    episodes = evaluation["closed_loop"]["episodes"]
    require(len(episodes) == 10, "Incomplete terminal evaluation")
    for episode in episodes:
        path = root / "closed_loop" / episode["folder"] / "client_result.json"
        require(path.resolve().is_relative_to(root.resolve()), "Native artifact path escapes run")
        detail = read(path)
        require(
            detail.get("server_episode_end") and detail["steps"] and detail["end_reason"] in {"success", "max_steps"},
            "Incomplete native episode",
        )
        require(
            not any(key in detail for key in ("execution_error", "termination_info_error", "server_episode_end_error")),
            "Native episode contains errors",
        )
        trace = [
            {key: step[key] for key in ("step_id", "continuous_action", "chunk_execute_horizon")}
            for step in detail["steps"]
        ]
        digest = hashlib.sha256(json.dumps(trace, sort_keys=True, allow_nan=False).encode()).hexdigest()
        require(digest == episode["action_trace_sha256"], "Native action trace changed")
        require(detail["termination_info"] == episode["termination_info"], "Native termination changed")
        require(
            detail["episode_id"] == episode["episode_id"]
            and detail["success"] == episode["success"] == detail["termination_info"]["success"],
            "Native identity or outcome changed",
        )


def collect(evidence_path: Path) -> dict[str, Any]:
    evidence = read(evidence_path)
    root = Path(evidence["training_output"]).resolve()
    runtime = Path(evidence["evaluation_output"]).resolve()
    source = Path(evidence["training_source"]).resolve()
    corrected_source = Path(evidence["evaluation_source"]).resolve()
    for path, key in (
        (root / "report.json", "training_report_sha256"),
        (runtime / "report.json", "evaluation_report_sha256"),
        (source / "source-manifest.json", "training_manifest_sha256"),
        (corrected_source / "source-manifest.json", "evaluation_manifest_sha256"),
    ):
        require(sha(path) == evidence[key], f"Receipt identity changed: {key}")
    before_digest, after_digest = verify_source_change(source, corrected_source)
    report, corrected = read(root / "report.json"), read(runtime / "report.json")
    validate_training_report(report, root)
    require(
        report["source_sha256"] == before_digest and corrected["source_digest"] == after_digest,
        "Receipt source mismatch",
    )
    require(
        corrected.get("passed") is True and corrected.get("formal_normal_pass") is False,
        "Corrected evaluation is incomplete or mislabeled",
    )
    require(corrected["inherited_training_report_sha256"] == sha(root / "report.json"), "Wrong inherited training")
    expected_stages = [
        f"{operation}-{name}" for name in ("initial", "full", "resumed") for operation in ("validate", "evaluate")
    ]
    require(
        [s["name"] for s in corrected["stages"]] == expected_stages
        and all(s.get("returncode") == 0 for s in corrected["stages"]),
        "Incomplete corrected stages",
    )
    seal_path = Path(evidence["evaluation_seal"])
    require(sha(seal_path) == corrected["seal_sha256"], "Evaluation seal changed")
    seal = read(seal_path)
    require(seal["source_digest"] == after_digest, "Wrong sealed runtime")
    for name, expected in seal["files"].items():
        require(sha(Path(name)) == expected, f"Sealed artifact changed: {name}")
    digests = {}
    for name in ("random-initializer", "zero-lr", "full", "resumed"):
        path = root / name
        digests[name] = checkpoint_digest(path)
        require(seal["checkpoints"].get(str(path)) == digests[name], f"Checkpoint changed: {name}")
    require(
        digests["full"] == report["trained_checkpoint_sha256"]
        and digests["random-initializer"] == report["initializer_sha256"],
        "Original checkpoint identity changed",
    )
    assets = report["assets"]
    stats_path = Path(assets["normalization"]["path"])
    require(sha(stats_path) == assets["normalization"]["sha256"], "Training statistics changed")
    for name, item in assets["files"].items():
        require(sha(stats_path.parent / "source" / name) == item["sha256"], f"Source dataset changed: {name}")
    for split in assets["splits"].values():
        split_root = Path(split["root"])
        require(sha(split_root / "meta/openpi_norm_stats.json") == sha(stats_path), "Split statistics changed")
        for episode in split["episode_ids"]:
            matches = [
                (name, item)
                for name, item in assets["files"].items()
                if Path(name).name == f"episode_{episode:06d}.parquet"
            ]
            require(len(matches) == 1, "Missing episode in pinned dataset")
            name, item = matches[0]
            require(sha(split_root / name) == item["sha256"], f"Split episode changed: {name}")
    from tools.ci.pi05_e2e_training import compare_runs

    with tempfile.TemporaryDirectory(prefix="enactive-sft-migration-") as scratch:
        training = compare_runs(
            argparse.Namespace(
                reference=root / "full",
                interrupted=root / "prefix",
                resumed=root / "resumed",
                steps=report["steps"],
                split_step=report["split_step"],
                atol=0.0,
                rtol=0.0,
                output=Path(scratch) / "comparison.json",
            )
        )
    require(training == report["training"] == read(root / "training.json"), "Training lineage comparison changed")
    stats = read(stats_path)["norm_stats"]
    control = check_control_training(
        root,
        root / "random-initializer",
        steps=report["steps"],
        prepared_norm_stats={"state": stats["state"], "action": stats["actions"]},
    )
    require(control == report["learning"]["zero_lr_weights"], "Zero-LR lineage changed")
    learning = check_learning(read(root / "loss-probe/loss-probe.json"))
    require(all(report["learning"][key] == value for key, value in learning.items()), "Learning probe changed")
    for name, continuation in (("full", None), ("prefix", root / "resumed")):
        order = verify_sample_order(
            root / name,
            assets["splits"]["train"],
            recipe="learning",
            source_files=assets["files"],
            continuation=continuation,
        )
        require(order == report["sample_order"], "Sample order changed")
    evaluations = {}
    for name, checkpoint in (("initial", "zero-lr"), ("full", "full"), ("resumed", "resumed")):
        evaluation = read(runtime / f"eval-{name}/evaluation.json")
        require(
            Path(evaluation["checkpoint"]).resolve() == root / checkpoint
            and Path(evaluation["policy_status"]["checkpoint"]).resolve() == root / checkpoint,
            "Evaluated another checkpoint",
        )
        stage = next(item for item in corrected["stages"] if item["name"] == f"evaluate-{name}")
        command = stage["command"]
        require(
            Path(command[command.index("--checkpoint") + 1]).resolve() == root / checkpoint
            and Path(command[command.index("--output") + 1]).resolve() == runtime / f"eval-{name}",
            "Corrected stage command belongs to another evaluation",
        )
        old = read(root / f"eval-{name}/evaluation.json")
        require(evaluation["settings"] == old["settings"], "Evaluation settings changed")
        require(evaluation["open_loop"] == old["open_loop"], "Reset-only migration changed open-loop")
        verify_native_artifacts(runtime / f"eval-{name}", evaluation)
        for previous, current in zip(
            old["closed_loop"]["episodes"][1:], evaluation["closed_loop"]["episodes"][1:], strict=True
        ):
            require(
                all(
                    previous[key] == current[key]
                    for key in ("episode_id", "success", "action_trace_sha256", "termination_info")
                ),
                "Later native episode changed",
            )
        evaluations[name] = evaluation
    paired = compare_evaluations(evaluations["full"], evaluations["resumed"], max_relative_regression=0.0)
    task = check_task_learning(evaluations["initial"], evaluations["full"], assets)
    require(paired["passed"] and task["proven"], "Corrected acceptance failed")
    require(paired == corrected["evaluation"] and task == corrected["task_learning"], "Corrected gates were edited")
    original_signature = numerical_signature(report, root, read(root / "eval-full/evaluation.json"))
    require(original_signature == report["measurements"], "Original measurements changed")
    combined = deepcopy(report)
    combined["task_learning"] = task
    signature = numerical_signature(combined, root, evaluations["full"])
    return {
        "measurements": signature,
        "source_sha256": after_digest,
        "provenance": {
            "scope": SCOPE,
            "evidence": str(evidence_path.resolve()),
            "evidence_sha256": sha(evidence_path),
            "training_output": str(root),
            "training_report_sha256": sha(root / "report.json"),
            "training_source_sha256": before_digest,
            "evaluation_source_sha256": after_digest,
            "evaluation_report_sha256": sha(runtime / "report.json"),
            "checkpoint_sha256": digests,
            "full_training_started": next(s["started"] for s in report["stages"] if s["name"] == "train-full"),
            "formal_normal_pass": False,
        },
    }


def promote(candidate: dict[str, Any], independent: dict[str, Any]) -> dict[str, Any]:
    require(
        candidate.get("migration_schema") == SCHEMA and candidate.get("verified") is False,
        "Expected an unverified migration candidate",
    )
    old, new = candidate["provenance"], independent["provenance"]
    for key in ("training_output", "training_report_sha256", "full_training_started"):
        require(old[key] != new[key], "Independent training must be a distinct completed execution")
    require(candidate["source_sha256"] == independent["source_sha256"], "Corrected runtimes differ")
    check_baseline(independent["measurements"], candidate)
    result = deepcopy(candidate)
    result["verified"] = True
    result["independent_verification"] = new
    return result


def original_baseline(report: dict[str, Any], path: Path, seal: dict[str, Any]) -> dict[str, Any]:
    """Only the original sealed calibration may supply migration tolerances."""
    require(
        Path(report["baseline"]["recorded"]).resolve() == path.resolve(),
        "Use the original recorded and sealed calibration baseline",
    )
    require(
        seal["files"].get(str(path.resolve())) == sha(path), "Original baseline is not bound by the evaluation seal"
    )
    baseline = read(path)
    require(baseline["measurements"] == report["measurements"], "Original calibration measurements differ")
    check_baseline(report["measurements"], baseline)
    require(baseline["source_sha256"] == report["source_sha256"], "Original baseline source differs")
    return baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("candidate", "verify"):
        command = commands.add_parser(mode)
        command.add_argument("--evidence", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        if mode == "candidate":
            command.add_argument("--original-baseline", required=True, type=Path)
        else:
            command.add_argument("--candidate", required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Refusing to overwrite an existing artifact")
    if args.mode == "verify":
        candidate = read(args.candidate)
        # Reject absent or reused independence before expensive checkpoint hashing.
        evidence = read(args.evidence)
        require(
            Path(evidence["training_output"]).resolve() != Path(candidate["provenance"]["training_output"]).resolve(),
            "Independent receipt cannot reuse calibration training",
        )
    if args.mode == "candidate":
        require(
            not args.output.resolve().is_relative_to(CI_ROOT / "fixtures"),
            "An unverified candidate cannot be written into CI fixtures",
        )
    result = collect(args.evidence)
    if args.mode == "candidate":
        report = read(Path(read(args.evidence)["training_output"]) / "report.json")
        seal = read(Path(read(args.evidence)["evaluation_seal"]))
        baseline = original_baseline(report, args.original_baseline, seal)
        result.update(
            schema="enactive.pi05-e2e-baseline.v1",
            migration_schema=SCHEMA,
            verified=False,
            tolerances=baseline["tolerances"],
        )
        result["provenance"]["original_baseline_sha256"] = sha(args.original_baseline)
        result["provenance"]["original_baseline"] = str(args.original_baseline.resolve())
    else:
        # Reaudit calibration rather than trusting a hand-edited candidate signature.
        calibration = collect(Path(candidate["provenance"]["evidence"]))
        require(
            calibration["measurements"] == candidate["measurements"]
            and calibration["provenance"]
            == {
                k: v
                for k, v in candidate["provenance"].items()
                if k not in {"original_baseline_sha256", "original_baseline"}
            },
            "Candidate evidence changed",
        )
        calibration_evidence = read(Path(candidate["provenance"]["evidence"]))
        calibration_report = read(Path(calibration_evidence["training_output"]) / "report.json")
        original_path = Path(calibration_report["baseline"]["recorded"]).resolve()
        bound_baseline = original_baseline(
            calibration_report, original_path, read(Path(calibration_evidence["evaluation_seal"]))
        )
        require(
            Path(candidate["provenance"]["original_baseline"]).resolve() == original_path
            and candidate["provenance"]["original_baseline_sha256"] == sha(original_path),
            "Candidate original baseline identity differs from sealed calibration",
        )
        require(candidate["tolerances"] == bound_baseline["tolerances"], "Candidate tolerances changed")
        result = promote(candidate, result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "verified": result["verified"], "scope": SCOPE}))


if __name__ == "__main__":
    main()
