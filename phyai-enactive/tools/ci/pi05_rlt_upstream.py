"""LIBERO adaptation of the pinned RLinf workflow, through Enactive owners.

The original ManiSkill control is a separate experiment. Its successful process
exit cannot establish either task learning or same-task integration equivalence.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import yaml

from tools.ci.pi05_e2e import checkpoint_digest, config_digests, SEED


PIN = "db66ac56d1aa4a9c8441c4026e4212b21811970d"


def online_config(feature: Path, args, *, bc_only: bool = False) -> dict:
    from tools.ci.pi05_rlt_e2e import online_config as legacy_config

    config = legacy_config(feature, args, recipe="smoke")
    config["algorithm"].update(
        gamma=0.99,
        tau=0.005,
        actor_lr=1e-4,
        critic_lr=1e-4,
        reference_dropout_prob=0.5,
        bc_prediction_source="sampled",
        bc_target_source="reference",
        bc_weight=1.0,
        q_weight=0.0 if bc_only else 1.0,
        update_epoch=5,
        rlt_schedule={
            "enable": True,
            "warmup_min_size": 10000,
            "warmup_post_collect_updates": 30000,
            "max_updates_per_train_step": 400,
            "train_every_transitions": 5,
            "train_every_episodes": 0,
        },
        actor_weight_schedule={
            "enable": True,
            "warmup_updates": 20000,
            "ramp_updates": 50000,
            "warmup_bc_weight": 7.0,
            "online_bc_weight": 2.5,
            "warmup_q_weight": 0.0 if bc_only else 0.05,
            "online_q_weight": 0.0 if bc_only else 0.45,
        },
    )
    config["rollout"].update(chunk_size=10, num_inference_steps=5)
    config["env"]["mujoco"].update(num_episodes=40, trials_per_task=50, repeat_episodes=True)
    config["training"].pop("updates_per_episode")
    config["training"].pop("replay_episodes", None)
    config["training"].update(
        schedule="rlinf",
        max_episodes=args.online_episodes,
        batch_size=512,
        replay_transitions=50000,
        checkpoint_keep_last=2,
        # Only evaluation videos are needed; thousands of training videos are
        # unnecessary for an outcome comparison. Confirmed journals remain.
        save_video=False,
    )
    return config


def admit_stage1(root: Path, expected_digest: str) -> dict:
    report = json.loads((root / "report.json").read_text())
    if not (
        report.get("passed") is True
        and report.get("recipe") == "upstream"
        and report.get("initialization") == "pretrained"
        and report.get("stage1_mode") == "pretrained_joint"
    ):
        raise ValueError("Stage 2 requires a completed pretrained joint upstream Stage 1")
    if report.get("reference_checkpoint_sha256") != expected_digest:
        raise ValueError("Stage 1 pretrained initializer identity differs")
    if report.get("config_sha256") != config_digests(root):
        raise ValueError("Stage 1 configuration changed after training")
    if report.get("trained_checkpoint_sha256") != checkpoint_digest(root / "full"):
        raise ValueError("Stage 1 feature checkpoint changed after training")
    runtime = yaml.safe_load((root / "runtime.yaml").read_text())["runtime"]
    if not (
        runtime["tune_vlm"]
        and runtime["tune_dit"]
        and runtime["objectives"]["action"] == 1.0
        and runtime["objectives"]["representation"] == 1.0
    ):
        raise ValueError("Stage 1 did not jointly train action and representation objectives")
    return report


def training_evidence(root: Path, *, bc_only: bool) -> dict:
    """Check actual updates and journal action sources; never use loss as success."""
    import torch
    from enactive.training.rl.common.rlt_journal import EpisodeJournal
    from enactive.training.rl.common.rlt_schedule import validate_schedule_state

    def integer(value, name):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            or int(value) != value
        ):
            raise AssertionError(f"Invalid {name} counter")
        return int(value)

    result = json.loads((root / "result.json").read_text())
    if result.get("fixture") is not False:
        raise ValueError("Upstream adaptation requires native simulator episodes")
    total = integer(result["critic_updates"], "critic_updates")
    expected_actors = (total + 3) // 4
    if integer(result["actor_updates"], "actor_updates") != expected_actors:
        raise AssertionError("Result actor/critic counters disagree")
    checkpoint = Path(result["checkpoint"])
    if (checkpoint / "complete").read_text().strip() != "three-worker-rlt-v2":
        raise AssertionError("Final learner checkpoint is incomplete")
    saved = torch.load(checkpoint / "runner.pt", map_location="cpu", weights_only=False)
    native_state = torch.load(checkpoint / "actor/native_state.pt", map_location="cpu", weights_only=False)
    if integer(native_state["update_step"], "checkpoint update_step") != total or native_state["pending_updates"]:
        raise AssertionError("Checkpoint learner counter differs or still has pending updates")
    validate_schedule_state(native_state.get("rlinf_schedule"), update_step=total)
    if total and native_state["rlinf_schedule"]["_warmup_ready_total_transitions"] < 10000:
        raise AssertionError("Learner updated before the specified replay warmup")
    journal = EpisodeJournal(saved["journal_dir"])
    finalized = journal.finalized()
    if (
        set(finalized) != set(native_state["ingested"])
        or len(finalized) != result["episodes"]
        or saved["rounds"] != result["episodes"]
    ):
        raise AssertionError("Final checkpoint, result and complete journal episodes disagree")
    ids, sources, positive, zero = set(), {"actor": 0, "vla": 0}, 0, 0
    for identity in finalized:
        metadata, rows, label = journal.read(identity)
        if integer(metadata["policy_version"], "journal policy_version") > total:
            raise AssertionError("Journal claims a policy version newer than the final learner")
        ids.add(metadata["environment_episode_id"])
        for row in rows:
            expected_source = "vla" if metadata["policy_version"] < 30000 else "actor"
            if row["source"] != expected_source:
                raise AssertionError("Recorded actions violated the learner-update warmup gate")
            sources[row["source"]] += 1
            positive += int((row["rewards"] > 0).sum())
            zero += int((row["rewards"] == 0).sum())
    updates = []
    for line in (root / "training_updates.jsonl").read_text().splitlines():
        row = json.loads(line)
        if any(key.startswith(("sac/", "critic/", "actor/")) for key in row):
            if any(not math.isfinite(v) for v in row.values() if isinstance(v, (int, float))):
                raise AssertionError("Nonfinite native learner metric")
            required = {
                "sac/critic_loss",
                "critic/grad_norm",
                "train/critic_updates",
                "train/actor_updates",
                "critic/sampled_positive_reward_fraction",
                "critic/sampled_zero_reward_fraction",
            }
            if not required.issubset(row):
                raise AssertionError("Missing required critic loss, gradient or counter evidence")
            fractions = [row["critic/sampled_positive_reward_fraction"], row["critic/sampled_zero_reward_fraction"]]
            if not all(0 <= value <= 1 for value in fractions) or not math.isclose(sum(fractions), 1.0, abs_tol=1e-6):
                raise AssertionError("Reward sample fractions are inconsistent")
            step = integer(row["train/critic_updates"], "logged critic_updates")
            if (
                step != len(updates) + 1
                or integer(row["train/actor_updates"], "logged actor_updates") != (step + 3) // 4
            ):
                raise AssertionError("Learner rows must be complete, unique and consecutive from update 1")
            has_actor = "sac/actor_loss" in row or any(key.startswith("actor/") for key in row)
            if has_actor != ((step - 1) % 4 == 0):
                raise AssertionError("Actor evidence is missing or occurs at the wrong learner update")
            if has_actor and not {
                "sac/actor_loss",
                "actor/grad_norm",
                "actor/bc_weight",
                "actor/q_weight",
                "actor/actor_weight_schedule_enabled",
                "actor/actor_weight_ramp_progress",
            }.issubset(row):
                raise AssertionError("Missing required actor loss, gradient or schedule evidence")
            updates.append(row)
    if len(updates) != total:
        raise AssertionError("Training log does not cover every checkpoint learner update")
    actor_rows = [row for row in updates if "actor/q_weight" in row]
    if len(actor_rows) != expected_actors:
        raise AssertionError("Actor log count differs from checkpoint actor updates")
    for row in actor_rows:
        # Upstream resolves weights before incrementing update_step.
        step = int(row["train/critic_updates"]) - 1
        progress = 0.0 if step < 20000 else min((step - 20000 + 1) / 50000, 1.0)
        expected_bc = 7.0 + progress * (2.5 - 7.0)
        expected_q = 0.0 if bc_only else 0.05 + progress * (0.45 - 0.05)
        if not (
            row["actor/actor_weight_schedule_enabled"] == 1.0
            and math.isclose(row["actor/actor_weight_ramp_progress"], progress, abs_tol=1e-6)
            and math.isclose(row["actor/bc_weight"], expected_bc, abs_tol=1e-6)
            and math.isclose(row["actor/q_weight"], expected_q, abs_tol=1e-6)
        ):
            raise AssertionError("Actual actor weights differ from the specified schedule")
    positives = [
        row["train/critic_updates"] for row in updates if row.get("critic/sampled_positive_reward_fraction", 0) > 0
    ]
    q_steps = [row["train/critic_updates"] for row in actor_rows if row["actor/q_weight"] > 0]
    return {
        "training_episode_ids": sorted(ids),
        "source_chunks": sources,
        "critic_updates": result["critic_updates"],
        "actor_updates": result["actor_updates"],
        "schedule_complete": any(row["actor/actor_weight_ramp_progress"] == 1.0 for row in actor_rows)
        and sources["actor"] > 0,
        "complete_learner_rows": len(updates),
        "complete_actor_rows": len(actor_rows),
        "positive_reward_steps": positive,
        "zero_reward_steps": zero,
        "positive_consumed_before_q_actor": bool(positives and q_steps and min(positives) <= max(q_steps)),
        "zero_consumed": any(row.get("critic/sampled_zero_reward_fraction", 0) > 0 for row in updates),
        "actual_weight_schedule_checked": bool(actor_rows),
    }


def admit_control(path: Path) -> dict:
    """Verify original execution receipts without upgrading them to learning evidence."""
    from types import SimpleNamespace
    from tools.ci.rlt_upstream_control import IMPORT_GUARD, configure, sha256, source_provenance

    path = path.resolve()
    control = json.loads(path.read_text())
    if not (
        control.get("schema_version") == 1
        and control.get("stage") == "stage2"
        and control.get("runtime_admitted") is True
        and control.get("dry_run") is False
        and control.get("process_exit_success") is True
        and control.get("returncode") == 0
        and control.get("config_resolved") is True
        and control.get("resolve_returncode") == 0
    ):
        raise ValueError("Original control requires a successful original Stage2 process, not a dry run")
    provenance = control.get("source", {})
    if provenance != source_provenance(Path(provenance["root"]).resolve(), "stage2"):
        raise ValueError("Original control source identity changed")
    artifacts = control.get("artifacts_sha256", {})
    required = {
        "control.yaml",
        "original-config.json",
        "resolved.yaml",
        "compose.log",
        "resolve.log",
        "run.log",
        "isolation/sitecustomize.py",
    }
    if not required.issubset(artifacts):
        raise ValueError("Original control is missing bound execution artifacts")
    for name, digest in artifacts.items():
        artifact = (path.parent / name).resolve()
        if not artifact.is_relative_to(path.parent) or sha256(artifact) != digest:
            raise ValueError(f"Original control artifact changed: {name}")
    if (path.parent / "isolation/sitecustomize.py").read_text() != IMPORT_GUARD:
        raise ValueError("Original runtime Enactive import guard differs")
    if sha256(path.parent / "control.yaml") != control.get("config_sha256") or sha256(
        path.parent / "resolved.yaml"
    ) != control.get("resolved_sha256"):
        raise ValueError("Original control resolved configuration identity differs")
    cfg = yaml.safe_load((path.parent / "control.yaml").read_text())
    if cfg != yaml.safe_load((path.parent / "resolved.yaml").read_text()):
        raise ValueError("Original owner resolved a different configuration")
    original = json.loads((path.parent / "original-config.json").read_text())
    source = Path(provenance["root"])
    if not Path(original["rlinf_origin"]).resolve().is_relative_to(source):
        raise ValueError("Original runtime imported a different RLinf source")
    expected_command = [
        control["runtime_python"],
        "-s",
        str(source / "examples/embodiment/train_embodied_agent.py"),
        "--config-path",
        str(path.parent),
        "--config-name",
        "control",
    ]
    if control.get("command") != expected_command or control.get("resolve_command") != [
        *expected_command,
        "--cfg",
        "job",
        "--resolve",
    ]:
        raise ValueError("Original control did not use the pinned synchronous entrypoint")
    inputs = control["inputs"]
    for name in ("model", "norm_stats"):
        identity = inputs[name]
        if (
            identity.get("exists") is not True
            or identity.get("full_content_verified") is not True
            or not identity["files"]
        ):
            raise ValueError(f"Original input was not verified at execution: {name}")
        for file in identity["files"]:
            actual = Path(file["path"])
            digest = file.get("sha256", "")
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or actual.stat().st_size != file["bytes"]
                or (file["bytes"] <= 1024**2 and sha256(actual) != digest)
            ):
                raise ValueError(f"Original input identity differs: {actual}")
    expected_cfg = configure(
        original["config"],
        SimpleNamespace(
            stage="stage2",
            output=path.parent,
            model=Path(inputs["model"]["path"]),
            norm_stats=Path(inputs["norm_stats"]["path"]),
            max_epochs=cfg["runner"]["max_epochs"],
            save_interval=cfg["runner"]["save_interval"],
        ),
    )
    if cfg != expected_cfg:
        raise ValueError("Original control differs from the declared no-expert recipe")
    return {
        **control,
        "original_learning_proven": False,
        "admission": {
            "receipt_path": str(path),
            "receipt_sha256": sha256(path),
            "source_and_artifacts_verified": True,
            "large_input_hashes": "Bound producer full hashes and current sizes; not rehashed during admission",
            "scope": "Original Stage2 entry completed; optimizer budget and task learning require separate evidence",
        },
    }


def assess(evaluations: dict, evidence: dict) -> dict:
    from tools.ci.pi05_rlt_e2e_behavior import _paired_evaluations

    metrics, successes, ids = _paired_evaluations(evaluations)
    learned, checks = successes["trained"], {}
    for name in ("teacher", "bc_only"):
        checks[f"preserves_{name}_successes"] = not (successes[name] - learned)
        checks[f"improves_{name}"] = bool(learned - successes[name])
    native = evidence["trained"]
    checks.update(
        schedules_completed=all(item["schedule_complete"] for item in evidence.values()),
        actual_weights_checked=all(item["actual_weight_schedule_checked"] for item in evidence.values()),
        reward_consumed=native["positive_consumed_before_q_actor"] and native["zero_consumed"],
        heldout=not any(set(ids) & set(item["training_episode_ids"]) for item in evidence.values()),
    )
    return {
        "task_learning": {
            "proven": all(checks.values()),
            "checks": checks,
            "scope": "Paired finite LIBERO canary; not original ManiSkill reproduction or population significance",
        },
        "successes": {name: len(value) for name, value in successes.items()},
        "episodes": [
            {"episode_id": identity, **{name: identity in value for name, value in successes.items()}}
            for identity in ids
        ],
        "open_loop": metrics,
    }


def initial_state_evidence(trained: Path, bc_only: Path) -> dict:
    """Require paired native state, not merely equal initialization seeds."""
    from tools.ci.pi05_rlt_e2e_checks import _equal, _snapshot

    paths = [root / "checkpoints/round-000000" for root in (trained, bc_only)]
    left, right = (_snapshot(path) for path in paths)
    for state in (left, right):
        if state["runner"]["rounds"] != 0 or state["native"]["update_step"] != 0:
            raise AssertionError("Paired initial checkpoints must precede collection and optimization")
    fields = ("learner", "target", "replay_metadata", "replay_index", "trajectories")
    for key in fields:
        _equal(left[key], right[key], f"bc_control/{key}")
    for key in ("rng", "replay_rng", "rlinf_schedule"):
        _equal(left["native"][key], right["native"][key], f"bc_control/native/{key}")
    # Q weights intentionally change the rollout contract/configuration digest.
    _equal(left["rollout"]["rng"], right["rollout"]["rng"], "bc_control/rollout_rng")
    return {
        "same_initial_state": True,
        "checkpoints": list(map(str, paths)),
        "exact_fields": [*fields, "rollout.rng", "native.rng", "native.replay_rng", "native.rlinf_schedule"],
        "scope": "Complete initial learner/target, optimizer/scheduler, replay and RNG; Q configuration differs",
    }


def run(args) -> None:
    from tools.ci.pi05_e2e_assets import prepare_learning_assets, verify_libero_environment
    from tools.ci.pi05_rlt_e2e import verify_sft_assets

    if args.initialization != "pretrained":
        raise ValueError("The upstream workflow requires pretrained pi05_base initialization")
    source = admit_stage1(args.sft_output, args.checkpoint_sha256)
    if type(args.online_episodes) is not int or args.online_episodes < 1:
        raise ValueError("online_episodes must be positive")
    if args.upstream_control_report is None:
        raise ValueError("Supply --upstream-control-report from the original ManiSkill control")
    control = admit_control(args.upstream_control_report)
    # Keep the control evidence even when it reports no improvement. Never
    # silently substitute Enactive's own execution for original RLinf.
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "enactive.rlt-upstream-adaptation.v1",
        "passed": False,
        "recipe": "upstream",
        "task_adaptation": "libero",
        "upstream_commit": PIN,
        "stages": [],
        "upstream_control": control,
        "cross_implementation_comparable": False,
        "scope": "Enactive LIBERO recipe adaptation; original control uses ManiSkill",
        "stage1_checkpoint_sha256": source["trained_checkpoint_sha256"],
    }
    env = {
        **os.environ,
        "PYTHONHASHSEED": str(SEED),
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "OMP_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "MUJOCO_GL": "osmesa",
        "PYOPENGL_PLATFORM": "osmesa",
    }

    def stage(name, command):
        report["stages"].append({"name": name, "command": command})
        print(f"[{name}]", flush=True)
        with (output / f"{name}.log").open("w") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        report["stages"][-1]["returncode"] = result.returncode
        if result.returncode:
            raise subprocess.CalledProcessError(result.returncode, command)

    try:
        report["simulator"] = verify_libero_environment(args.libero_root, args.libero_python)
        assets = prepare_learning_assets(args.assets or output / "assets", libero_root=args.libero_root)
        verify_sft_assets(source["assets"], assets)
        feature = args.sft_output / "full"
        stage("validate-feature", [sys.executable, "-m", "cli", "ckpt", "validate", str(feature)])
        runs, evidence = {}, {}
        for name in ("trained", "bc_only"):
            config = online_config(feature, args, bc_only=name == "bc_only")
            config["training"]["output_dir"] = str(output / name)
            path = output / f"{name}.yaml"
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            stage(
                f"train-{name}",
                [sys.executable, "-m", "cli", "train", "--config", str(path), "--python", sys.executable],
            )
            results = list((output / name).glob("*/*/result.json"))
            if len(results) != 1:
                raise ValueError(f"Expected one native result for {name}")
            runs[name] = results[0].parent
            evidence[name] = training_evidence(runs[name], bc_only=name == "bc_only")
            if checkpoint_digest(feature) != source["trained_checkpoint_sha256"]:
                raise AssertionError("Stage 2 changed its frozen Stage 1 checkpoint")
        report["bc_control"] = initial_state_evidence(runs["trained"], runs["bc_only"])
        evaluations = {}
        for name, checkpoint in (("teacher", feature), *((name, root / "policy") for name, root in runs.items())):
            stage(
                f"evaluate-{name}",
                [
                    sys.executable,
                    "-m",
                    "tools.ci.pi05_e2e_evaluation",
                    "--checkpoint",
                    str(checkpoint),
                    "--dataset",
                    assets["splits"]["external_holdout"]["root"],
                    "--sample-indices",
                    *map(str, range(0, 85, 5)),
                    "--libero-root",
                    str(args.libero_root),
                    "--libero-python",
                    str(args.libero_python),
                    "--output",
                    str(output / f"eval-{name}"),
                    "--seed",
                    str(SEED),
                    "--episodes",
                    "10",
                    "--trials-per-task",
                    "50",
                    "--episode-offset",
                    "40",
                    "--suite",
                    "libero_spatial",
                    "--max-steps",
                    "220",
                    "--inference-steps",
                    "5",
                    "--execute-horizon",
                    "10",
                    "--open-loop-horizon",
                    "5",
                ],
            )
            evaluations[name] = json.loads((output / f"eval-{name}/evaluation.json").read_text())
        report["training"] = evidence
        report["behavior"] = assess(evaluations, evidence)
        if args.require_task_learning and not report["behavior"]["task_learning"]["proven"]:
            raise AssertionError("Matched LIBERO task-learning gate failed; see measured outcomes")
        report["passed"] = True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
