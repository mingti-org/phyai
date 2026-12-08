"""Freeze the verified RLinf RLT trajectory and check only Enactive submissions."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import gzip
import hashlib
from itertools import zip_longest
import json
import math
from pathlib import Path
import re

from tools.ci import rlt_stage2_alignment as stage2
from tools.ci.rlt_upstream_control import PIN, sha256


SCHEMA = "enactive.rlt.golden.v1"
SPEC_SCHEMA = "enactive.rlt.golden-candidate.v1"
DEFAULT_GOLDEN = Path(__file__).parent / "fixtures/rlt_maniskill_v1"
STEPS, RANKS, MICROBATCHES = 2000, 8, 32
STAGE1_SCHEMA = "continuous-stage1-parity.v1"
STEM_VARIANT = "stem_module_call_explicit_repair"
STEP_STREAM = "stage1-steps.jsonl.gz"
EVENT_STREAM = "stage2-events.jsonl.gz"
STAGE1_LOSSES = {"loss", "vla_loss", "rlt_loss"}
POLICY_METADATA = {"config.json", "checkpoint_manifest.json"}
require = stage2._require


def _encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _fingerprint(value: object) -> str:
    return hashlib.sha256(_encode(value)).hexdigest()


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _write_jsonl(path: Path, rows) -> None:
    with path.open("xb") as target, gzip.GzipFile(fileobj=target, filename="", mode="wb", mtime=0) as output:
        for row in rows:
            output.write(_encode(row) + b"\n")


def _read_jsonl(directory: Path, name: str, manifest: dict) -> list:
    path = directory / name
    require(sha256(path) == manifest["streams"][name], f"Golden stream digest differs: {name}")
    with gzip.open(path, mode="rb") as stream:
        return [json.loads(line) for line in stream]


def _stage1_step(path: Path, *, arm: str, step: int, rank: int) -> dict:
    row = stage2._json(path)
    micro = row["micro"]
    require(
        (row["schema"], row["arm"], row["step"], row["rank"]) == (STAGE1_SCHEMA, arm, step, rank)
        and row["optimizer_steps_after"] == step + 1
        and row["global_consumed_microbatches"] == (step + 1) * MICROBATCHES
        and micro["microbatches"] == len(micro["micro_digests"]) == MICROBATCHES
        and micro["all_input_and_rng_values_finite"] is True
        and row["compute_before"]["passed"] is True
        and row["compute_after"] == row["compute_before"]
        and row["inactive"]["passed"] is True,
        f"Incomplete Stage 1 observation at step {step + 1}, rank {rank}",
    )
    exact = {
        key: row[key] for key in ("micro", "norm", "lr_used", "lr_after_scheduler", "trainer_metrics", "compute_before")
    }
    exact["clip"] = [{key: value for key, value in item.items() if key != "parameter_inputs"} for item in row["clip"]]
    losses = {key: row["trainer_metrics"][key] for key in sorted(STAGE1_LOSSES)}
    return {"sha256": _fingerprint(exact), "losses": losses}


def _step_path(trace: Path, rank: int, step: int) -> Path:
    return trace / f"rank-{rank}/steps/step-{step:06d}.json"


def _capture_names(sampled: list[int]):
    for rank in range(RANKS):
        yield f"rank-{rank}/hashes/initial.json"
        for step in sampled:
            phases = ("gradient", "postclip", "optimizer") if rank == 0 else ("optimizer",)
            for phase in phases:
                yield f"rank-{rank}/hashes/{phase}-{step:06d}.json"
        for step in (1000, STEPS):
            for phase in ("before", "after"):
                yield f"rank-{rank}/hashes/save-{step}-{phase}.json"


def _capture_digest(path: Path) -> str:
    raw = stage2._json(path)
    return _fingerprint(
        {
            **{key: raw[key] for key in ("phase", "canonical_tensor_count", "canonical_parameter_numel")},
            "records": {
                name: {key: value for key, value in fields.items() if key != "source"}
                for name, fields in raw["records"].items()
            },
        }
    )


def _stage1_candidate(paths: dict, golden: dict, steps: list[dict]) -> Path:
    trace = stage2._absolute(paths["trace"], "Stage 1 Enactive trace")
    policy = stage2._absolute(paths["policy"], "Stage 1 Enactive policy")
    launch = stage2._json(stage2._absolute(paths["launch_receipt"], "Stage 1 Enactive launch receipt"))
    require(
        launch["arm"] == "enactive"
        and launch["fresh_training"] is True
        and launch["observed_worker_run_returned"] is True
        and launch["returncode"] == 0
        and launch["finished_unix"]
        and Path(launch["actor"]).resolve() == policy.parent
        and policy.name == "policy",
        "Stage 1 policy is not the final export of the Enactive run",
    )
    for rank in range(RANKS):
        root = trace / f"rank-{rank}"
        initial = stage2._json(root / "initial.json")
        save = stage2._json(root / f"saves/save-{STEPS}.json")
        require(
            initial["arm"] == save["arm"] == "enactive"
            and initial["rank"] == save["rank"] == rank
            and initial["fresh"] is True
            and initial["world_size"] == RANKS
            and initial["total_steps"] == STEPS
            and initial["accumulation"] == MICROBATCHES
            and str(initial["job_id"]) == str(launch["job_id"])
            and save["step"] == save["optimizer_steps"] == STEPS
            and save["rng_unchanged"] is True
            and save["rng_after"] == save["rng_before"]
            and Path(save["save_path"]).resolve() == policy.parent,
            f"Stage 1 final checkpoint is not bound to the training trace at rank {rank}",
        )
    for index, expected in enumerate(steps):
        step, rank = divmod(index, RANKS)
        actual = _stage1_step(_step_path(trace, rank, step), arm="enactive", step=step, rank=rank)
        if actual != expected:
            delta = stage2._difference(expected["losses"], actual["losses"], "loss")
            raise ValueError(f"Stage 1 first difference at step {step + 1}, rank {rank}: {delta or 'step digest'}")
    for name, expected in golden["enactive_captures"].items():
        require(_capture_digest(trace / name) == expected, f"Stage 1 sampled tensor state differs: {name}")
    return policy


def _handoff(stage1_policy: Path, stage2_policy: Path, expected: dict[str, str]) -> dict:
    """Seal the actual Stage 2 input and check the one documented config derivation."""
    source_config = stage2._json(stage1_policy / "config.json")
    loaded_config = stage2._json(stage2_policy / "config.json")
    derived = deepcopy(source_config)
    require(
        source_config["visual_memory"]["image_batch_size"] in (16, 48),
        "Stage 1 → Stage 2 handoff has an unexpected image batch size",
    )
    derived["visual_memory"]["image_batch_size"] = 48
    require(_encode(derived) == _encode(loaded_config), "Stage 1 → Stage 2 handoff changed other model config fields")
    source_manifest = stage2._json(stage1_policy / "checkpoint_manifest.json")
    loaded_manifest = stage2._json(stage2_policy / "checkpoint_manifest.json")
    require(source_manifest["global_step"] == STEPS, f"Stage 1 → Stage 2 handoff requires the step {STEPS} policy")
    if memory := source_manifest.get("runtime", {}).get("visual_memory"):
        require(
            memory["image_batch_size"] == source_config["visual_memory"]["image_batch_size"],
            "Stage 1 policy manifest and config disagree on image batch size",
        )
        memory["image_batch_size"] = 48
    require(
        _encode(source_manifest) == _encode(loaded_manifest), "Stage 1 → Stage 2 handoff changed the policy manifest"
    )
    for name, digest in expected.items():
        target = stage2._artifact(stage2_policy, name)
        require(sha256(target) == digest, f"Stage 1 → Stage 2 handoff: Stage 2 input differs from the run seal: {name}")
        if name not in POLICY_METADATA:
            source = stage2._artifact(stage1_policy, name)
            require(
                source.samefile(target) or sha256(source) == digest,
                f"Stage 1 → Stage 2 handoff: Stage 2 used a different Stage 1 policy file: {name}",
            )
    return {
        "stage1_policy": str(stage1_policy),
        "stage2_feature": str(stage2_policy),
        "feature_sha256": expected,
        "image_batch_size": [source_config["visual_memory"]["image_batch_size"], 48],
    }


def _check_reference_feature(second: dict, feature: Path, seal: dict) -> str:
    original = second["feature_sha256"]
    if seal == original:
        return "archived"
    require(
        {key: value for key, value in seal.items() if key not in POLICY_METADATA}
        == {key: value for key, value in original.items() if key not in POLICY_METADATA},
        "Stage 2 feature weights or sidecars differ from the golden policy",
    )
    metadata = {name: _fingerprint(stage2._json(stage2._artifact(feature, name))) for name in POLICY_METADATA}
    require(
        metadata == second.get("migrated_feature_metadata"), "Stage 2 feature config or manifest differs from golden"
    )
    return "migrated"


def _event(raw: bytes, path: Path, line: int) -> dict:
    row = stage2._record(raw, path, line)
    require(type(row["index"]) is int and row["index"] == line - 1, f"Stage 2 event index differs at line {line}")
    return {"sha256": hashlib.sha256(raw).hexdigest(), "event": row["event"], "losses": stage2._losses(row)}


def _event_summary(events: list[dict], budget: list[dict], recipe: dict) -> dict:
    after = stage2._expected_counts(budget, recipe)
    expected = {**after, **{name.replace("/after", "/before"): count for name, count in after.items()}}
    counts = Counter(row["event"] for row in events)
    require(all(after.values()) and counts == expected, "Golden Stage 2 event coverage differs from update budget")
    loss_values = 0
    for index, row in enumerate(events, 1):
        name, losses = row["event"], row["losses"]
        required = {stage2.MICROBATCH_LOSSES[name]} if name in stage2.MICROBATCH_LOSSES else set()
        if name == "update/after":
            required = {"$/str:'metrics'/str:'sac/critic_loss'"}
        allowed = stage2.UPDATE_LOSSES if name == "update/after" else required
        require(
            required <= losses.keys() <= allowed and _digest(row["sha256"]),
            f"Golden Stage 2 event or loss digest is incomplete at event {index}",
        )
        loss_values += len(losses)
    return {
        "counts": dict(counts),
        "expected_counts": after,
        "events": len(events),
        "loss_values": loss_values,
        "schedule_budgets": budget,
    }


def _compare_stage2(path: Path, expected: list[dict], *, exact: bool, prefix: bool = False) -> dict:
    label = "event" if exact else "round"
    count, digest = 0, hashlib.sha256()
    with path.open("rb") as stream:
        for index, (raw, reference) in enumerate(zip_longest(stream, expected), 1):
            if prefix and (raw is None or not raw.endswith(b"\n")):
                break  # Ignore only the writer's incomplete final line.
            require(raw is not None and reference is not None, f"Stage 2 stream length differs at {label} {index}")
            if exact and hashlib.sha256(raw).hexdigest() == reference["sha256"]:
                actual = reference
            else:
                actual = _event(raw, path, index) if exact else stage2._record(raw, path, index)
            if actual != reference:
                loss = stage2._difference(reference["losses"], actual["losses"], "loss") if exact else None
                delta = loss or stage2._difference(reference, actual)
                raise ValueError(
                    f"Stage 2 first difference at {label} {index} ({reference.get('event', 'schedule')}): {delta}"
                )
            count = index
            digest.update(raw)
    return {"records": count, "sha256": digest.hexdigest()}


def _weights(path: Path, arm: str, fixed_std: float) -> dict:
    import torch

    evidence = {}
    for name in stage2.CHECKPOINT_FILES[2:]:
        tensors = stage2._canonical_weights(path, name, arm, fixed_std)
        evidence[name] = {
            key: {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "sha256": hashlib.sha256(value.contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest(),
            }
            for key, value in tensors.items()
        }
    return evidence


def _load_golden(directory: Path) -> tuple[dict, list[dict], list[dict], dict]:
    manifest = stage2._json(directory / "manifest.json")
    require(
        manifest["schema"] == SCHEMA and manifest["task"] == stage2.TASK and manifest["rlinf_commit"] == PIN,
        "Unexpected RLinf RLT golden identity",
    )
    first, second = manifest["stage1"], manifest["stage2"]
    steps = _read_jsonl(directory, STEP_STREAM, manifest)
    events = _read_jsonl(directory, EVENT_STREAM, manifest)
    require(
        first["variant"] == STEM_VARIANT
        and first["steps"] == STEPS
        and first["ranks"] == RANKS
        and first["microbatches"] == MICROBATCHES
        and len(steps) == STEPS * RANKS
        and len(first["sampled_steps"]) == len(set(first["sampled_steps"])) > 0
        and STEPS - 1 in first["sampled_steps"]
        and set(first["enactive_captures"]) == set(_capture_names(first["sampled_steps"]))
        and all(map(_digest, first["enactive_captures"].values())),
        "Incomplete Stage 1 golden coverage",
    )
    for index, row in enumerate(steps):
        require(
            _digest(row["sha256"])
            and row["losses"].keys() == STAGE1_LOSSES
            and all(type(x) in (float, int) and math.isfinite(x) for x in row["losses"].values()),
            f"Invalid Stage 1 golden at step {index // RANKS + 1}, rank {index % RANKS}",
        )
    require(
        _digest(first["native_checkpoint_sha256"])
        and first["native_checkpoint_sha256"] == second["native_feature_sha256"]
        and {"config.json", "normalization.json", "checkpoint_manifest.json"} <= second["feature_sha256"].keys()
        and any(name.endswith(".safetensors") for name in second["feature_sha256"])
        and all(map(_digest, second["feature_sha256"].values())),
        "Golden Stage 1 → Stage 2 checkpoint binding differs",
    )
    if "migrated_feature_metadata" in second:
        metadata = second["migrated_feature_metadata"]
        require(
            metadata.keys() == POLICY_METADATA and all(map(_digest, metadata.values())),
            "Invalid migrated policy metadata in the golden",
        )
    schedule = second["schedule"]
    require(len(schedule) == stage2.ROUNDS, "Incomplete Stage 2 golden schedule")
    summary = _event_summary(events, stage2._budget(schedule, second["recipe"]), second["recipe"])
    require(summary == second["event_summary"], "Golden Stage 2 coverage differs from the archived run")
    return manifest, steps, events, summary


def _verify_stage2(second: dict, events: list[dict], summary: dict, candidate: stage2.Attempt) -> dict:
    common_recipe = stage2._common_recipe(candidate.config)
    require(common_recipe == second["recipe"], "Stage 2 resolved recipe differs from golden")
    require(
        second["control_receipt_sha256"] in candidate.binding["source_sha256"].values(), "Wrong Stage 2 RLinf control"
    )
    require(stage2._startup(candidate) == second["startup_binding_sha256"], "Wrong Stage 2 startup reference")
    require(
        [item["name"] for item in candidate.binding["allocation"]] == second["devices"], "Stage 2 device models differ"
    )
    schedule = _compare_stage2(candidate.stream(stage2.SCHEDULE), second["schedule"], exact=False)
    updates = _compare_stage2(candidate.stream(stage2.UPDATES), events, exact=True)
    require(
        updates["sha256"] == candidate.exact["stream_sha256"] == second["updates_sha256"]
        and schedule["sha256"] == second["schedule_sha256"]
        and all(
            candidate.exact[key] == summary[key] for key in ("counts", "expected_counts", "events", "schedule_budgets")
        ),
        "Enactive Stage 2 completion receipt differs from the observed streams",
    )
    stage2._keyed_replay(candidate, stage2.ROUNDS)
    checkpoint_path, checkpoint = stage2._checkpoint(candidate, stage2.ROUNDS)
    require(
        all(checkpoint[key] == second["replay"][key] for key in second["replay"]),
        "Stage 2 final replay checkpoint differs from golden",
    )
    weights = _weights(checkpoint_path, "enactive", second["recipe"]["actor"]["model"]["fixed_std"])
    delta = stage2._difference(second["weights"], weights, "checkpoint")
    require(delta is None, f"Stage 2 final parameters differ from golden: {delta}")
    evaluation = stage2._evaluation(candidate, stage2.ROUNDS)
    delta = stage2._difference(second["evaluation"], {k: evaluation[k] for k in ("rounds", "scalars")}, "evaluation")
    require(delta is None, f"Stage 2 reported evaluation differs from golden: {delta}")
    return {"passed": True, "job_id": candidate.binding["job_id"], "rounds": schedule["records"], **summary}


def verify_chain(spec: dict, output: Path, *, directory: Path = DEFAULT_GOLDEN) -> dict:
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise FileExistsError(f"Workflow output must be a new directory: {output}") from None
    report = {"schema": SPEC_SCHEMA, "passed": False, "task": stage2.TASK}
    try:
        require(spec.get("schema") == SPEC_SCHEMA, "Expected a single Enactive RLT candidate spec")
        golden, steps, events, summary = _load_golden(directory)
        report["golden_sha256"] = sha256(directory / "manifest.json")
        policy = _stage1_candidate(spec["stage1"], golden["stage1"], steps)
        report["stage1"] = {"passed": True, "steps": STEPS, "ranks": RANKS, "microbatches_per_step": MICROBATCHES}
        second = golden["stage2"]
        candidate = stage2._load_attempt("enactive", spec["stage2"], stage2.ROUNDS)
        feature = stage2._absolute(spec["stage2"]["feature_checkpoint"], "Stage 2 Enactive feature")
        bound = candidate.config["rollout"]["rlt_feature_model"]["model_path"]
        require(Path(bound).resolve() == feature, "Stage 2 feature path does not match the actual run binding")
        seal = stage2._portable_manifest(candidate)
        require(
            candidate.config["contract"]["feature"]["prompt_recipe_sha256"] == second["feature_prompt_sha256"],
            "Stage 2 feature prompt differs from golden",
        )
        profile = _check_reference_feature(second, feature, seal)
        report["handoff"] = {"passed": True, "profile": profile, **_handoff(policy, feature, seal)}
        report["stage2"] = _verify_stage2(second, events, summary, candidate)
        report["passed"] = True
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    (output / "complete.json").write_bytes(_encode(report) + b"\n")
    return report


def _export_steps(trace: Path):
    for step in range(STEPS):
        for rank in range(RANKS):
            native, enactive = (
                _stage1_step(_step_path(trace / arm, rank, step), arm=arm, step=step, rank=rank) for arm in stage2.ARMS
            )
            require(native == enactive, f"Stage 1 first difference at step {step + 1}, rank {rank}")
            yield native


def _export_events(path: Path, expected_sha256: str):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for index, raw in enumerate(stream, 1):
            digest.update(raw)
            yield _event(raw, path, index)
    require(digest.hexdigest() == expected_sha256, "Stage 2 reference updates changed during export")


def export_golden(archive: Path, stage2_spec: dict, directory: Path, *, migrated_feature: Path | None = None) -> dict:
    """Publish from the original Stage 1 audit and a revalidated Stage 2 pair."""
    directory.mkdir(parents=True, exist_ok=False)
    trace = archive / "trace"
    comparison_path = trace / "comparison.json"
    weights_path = archive / f"weight-comparison-{STEPS}.json"
    comparison, weights = map(stage2._json, (comparison_path, weights_path))
    require(
        comparison["schema"] == STAGE1_SCHEMA
        and comparison["passed"] is True
        and comparison["final_revalidation"] is True
        and comparison["completed_step_comparisons"] == comparison["total_steps"] == STEPS
        and comparison["ranks_each"] == comparison["world_size"] == RANKS
        and comparison["microbatches_per_step_per_rank"] == MICROBATCHES
        and all(comparison["save_checks"][str(step)]["passed"] is True for step in (1000, STEPS))
        and weights["step"] == STEPS
        and weights["comparison_completed"] is True
        and weights["all_common_parameters_exact"] is True
        and weights["all_common_parameters_finite"] is True
        and weights["common_parameter_count"] == 873
        and weights["own_training_to_portable"]["all_exported_tensor_values_dtypes_shapes_exact"] is True
        and weights["initialization_contract"]["native_reference_variant"] == STEM_VARIANT,
        "Stage 1 requires the completed eight-rank trace, saved weight comparison and corrected reference provenance",
    )
    print("Rechecking the original Stage 2 schedule, update streams, startup and checkpoints", flush=True)
    proof = stage2.verify_alignment(stage2_spec)
    require(
        weights["saved_artifacts"]["native"]["sha256"] == proof["inputs"]["native_feature"]["sha256"],
        "Stage 2 RLinf did not consume the validated Stage 1 weights",
    )
    feature_seal = {name: record["sha256"] for name, record in proof["inputs"]["enactive_feature"].items()}
    policy = Path(weights["saved_artifacts"]["enactive"]["path"]).parents[1] / "policy"
    staged = Path(stage2_spec["arms"]["enactive"]["feature_checkpoint"])
    _handoff(policy.resolve(), staged.resolve(), feature_seal)
    enactive = stage2._load_attempt("enactive", stage2_spec["arms"]["enactive"], stage2.ROUNDS)
    prompt_sha = enactive.config["contract"]["feature"]["prompt_recipe_sha256"]

    native = stage2._load_attempt("native", stage2_spec["arms"]["native"], stage2.ROUNDS)
    recipe = stage2._common_recipe(native.config)
    schedule = [json.loads(line) for line in native.stream(stage2.SCHEDULE).read_bytes().splitlines()]
    print("Saving Stage 1 update fingerprints and Stage 2 reference events", flush=True)
    _write_jsonl(directory / EVENT_STREAM, _export_events(native.stream(stage2.UPDATES), proof["updates"]["sha256"]))
    _write_jsonl(directory / STEP_STREAM, _export_steps(trace))
    streams = {name: sha256(directory / name) for name in (STEP_STREAM, EVENT_STREAM)}
    event_summary = _event_summary(
        _read_jsonl(directory, EVENT_STREAM, {"streams": streams}), stage2._budget(schedule, recipe), recipe
    )
    require(event_summary["loss_values"] == proof["updates"]["loss_values"], "Export lost Stage 2 loss evidence")
    checkpoint = proof["arms"]["native"]["checkpoint"]
    sampled = comparison["full_state_steps"]
    manifest = {
        "schema": SCHEMA,
        "task": stage2.TASK,
        "rlinf_commit": PIN,
        "streams": streams,
        "stage1": {
            "steps": STEPS,
            "ranks": RANKS,
            "microbatches": MICROBATCHES,
            "variant": STEM_VARIANT,
            "stem_overlay": {
                key: val
                for key, val in weights["initialization_contract"]["native_stem_overlay_contract"].items()
                if key in {"base_sha256", "overlay_sha256", "patch_sha256", "runtime_source_unmodified"}
            },
            "jobs": {arm: stage2._json(trace / arm / "rank-0/initial.json")["job_id"] for arm in stage2.ARMS},
            "checked_utc": comparison["checked_utc"],
            "trace_report_sha256": sha256(comparison_path),
            "weight_report_sha256": sha256(weights_path),
            "native_checkpoint_sha256": weights["saved_artifacts"]["native"]["sha256"],
            "sampled_steps": sampled,
            "enactive_captures": {name: _capture_digest(trace / "enactive" / name) for name in _capture_names(sampled)},
        },
        "stage2": {
            "jobs": {arm: proof["arms"][arm]["job_id"] for arm in stage2.ARMS},
            "startup_binding_sha256": proof["original_reference_binding_sha256"],
            "control_receipt_sha256": proof["inputs"]["native_control"]["sha256"],
            "native_feature_sha256": proof["inputs"]["native_feature"]["sha256"],
            "feature_sha256": feature_seal,
            "feature_prompt_sha256": prompt_sha,
            "devices": [item["name"] for item in native.binding["allocation"]],
            "recipe": recipe,
            "schedule": schedule,
            "event_summary": event_summary,
            "schedule_sha256": proof["schedule"]["sha256"],
            "updates_sha256": proof["updates"]["sha256"],
            "original_prefix": {
                key: {
                    "records": proof[key]["original_prefix_records"],
                    "sha256": proof[key]["original_prefix_sha256"],
                }
                for key in ("schedule", "updates")
            },
            "replay": {key: checkpoint[key] for key in ("replay", "replay_index_sha256", "cached_shards")},
            "weights": _weights(Path(checkpoint["realpath"]), "native", recipe["actor"]["model"]["fixed_std"]),
            "evaluation": {key: proof["evaluation"]["native"][key] for key in ("rounds", "scalars")},
        },
    }
    if migrated_feature is not None:
        from enactive.training.rl.common.rlt_assets import feature_identity

        feature = feature_identity(migrated_feature, compute_precision="checkpoint", parameter_precision="auto")
        require(feature["prompt_recipe_sha256"] == prompt_sha, "Migrated feature prompt differs from the original")
        metadata = {name: _fingerprint(stage2._json(migrated_feature / name)) for name in POLICY_METADATA}
        manifest["stage2"]["migrated_feature_metadata"] = metadata
        _check_reference_feature(manifest["stage2"], migrated_feature, feature["files"])
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    check = commands.add_parser("check", help="Check the recorded golden without models or a GPU")
    check.add_argument("--golden-dir", type=Path, default=DEFAULT_GOLDEN)
    export = commands.add_parser("export", help="Build a new golden from reviewed original experiments")
    export.add_argument("--stage1-archive", type=Path, required=True)
    export.add_argument("--stage2-spec", type=Path, required=True)
    export.add_argument("--golden-dir", type=Path, required=True)
    export.add_argument(
        "--migrated-feature", type=Path, help="Reviewed offline migration of the Stage 2 feature policy"
    )
    prefix = commands.add_parser("check-prefix", help="Check complete lines of a running Enactive Stage 2 attempt")
    prefix.add_argument("--attempt", type=Path, required=True)
    prefix.add_argument("--golden-dir", type=Path, default=DEFAULT_GOLDEN)
    args = parser.parse_args()
    try:
        if args.mode == "export":
            export_golden(
                args.stage1_archive,
                stage2._json(args.stage2_spec),
                args.golden_dir,
                migrated_feature=args.migrated_feature,
            )
        golden, _, events, summary = _load_golden(args.golden_dir)
        if args.mode == "check-prefix":
            observation = args.attempt / "enactive/observation"
            schedule = _compare_stage2(
                observation / stage2.SCHEDULE, golden["stage2"]["schedule"], exact=False, prefix=True
            )
            updates = _compare_stage2(observation / stage2.UPDATES, events, exact=True, prefix=True)
            print(f"Matched {schedule['records']} saved rounds and {updates['records']} saved events")
        else:
            print(
                f"RLinf RLT golden: {STEPS} Stage 1 steps × {RANKS} ranks, {stage2.ROUNDS} Stage 2 rounds, "
                f"{summary['events']} events, {summary['loss_values']} loss records"
            )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
