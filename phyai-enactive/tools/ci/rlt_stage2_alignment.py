"""Read-only acceptance gate for a pair of instrumented ManiSkill Stage 2 attempts."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import re
from typing import Any
from uuid import UUID

import yaml

from tools.ci.rlt_upstream_control import PIN

SCHEMA = "enactive.stage2.continuous-alignment.v1"
TASK = "ManiSkill/PegInsertionSideWideClearance-v1"
ROUNDS = 300
DEVICES = 4
ARMS = ("native", "enactive")
SCHEDULE = "exact-schedule.jsonl"
UPDATES = "exact-updates.jsonl"
MICROBATCH_LOSSES = {
    "forward_critic/after": "$/str:'result'/0",
    "forward_actor/after": "$/str:'result'/0",
}
UPDATE_LOSSES = {f"$/str:'metrics'/str:'sac/{role}_loss'" for role in ("critic", "actor", "alpha")}
CHECKPOINT_FILES = (
    "dcp_checkpoint/.metadata",
    "dcp_checkpoint/__0_0.distcp",
    "model_state_dict/full_weights.pt",
    "sac_components/target_model/checkpoint_rank_0.pt",
)


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _absolute(value: str | Path, label: str) -> Path:
    path = Path(value)
    _require(path.is_absolute(), f"{label} must be an explicit absolute path: {path}")
    return path.resolve(strict=True)


def _artifact(root: Path, name: str) -> Path:
    relative = Path(name)
    _require(not relative.is_absolute() and ".." not in relative.parts, f"Expected an attempt-relative path: {name}")
    path = (root / relative).resolve(strict=True)
    _require(path.is_relative_to(root) and path.is_file(), f"Artifact is outside the attempt or not a file: {path}")
    return path


def _object(value: Any, label: str) -> dict:
    _require(isinstance(value, dict), f"Expected a JSON object: {label}")
    return value


def _json(path: Path) -> dict:
    return _object(json.loads(path.read_bytes()), str(path))


def _record(raw: bytes, source: Path, line: int) -> dict:
    _require(raw.endswith(b"\n"), f"Unterminated JSONL record at {source}:{line}")
    try:
        return _object(json.loads(raw), str(source))
    except ValueError as error:
        raise ValueError(f"Invalid JSONL record at {source}:{line}: {error}") from error


def _difference(left: Any, right: Any, field: str = "record") -> dict | None:
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            if key not in left or key not in right:
                return {"field": f"{field}.{key}", "native": left.get(key), "enactive": right.get(key)}
            if delta := _difference(left[key], right[key], f"{field}.{key}"):
                return delta
        return None
    if type(left) is not type(right) or left != right:
        return {"field": field, "native": left, "enactive": right}
    return None


@dataclass(frozen=True)
class Attempt:
    name: str
    root: Path
    config_path: Path
    config: dict
    binding: dict
    binding_sha256: str
    receipt: dict
    exact: dict

    @property
    def observation(self) -> Path:
        return self.root / self.name / "observation"

    def stream(self, name: str) -> Path:
        return _artifact(self.root, f"{self.name}/observation/{name}")


def _load_attempt(name: str, paths: dict, rounds: int) -> Attempt:
    root = _absolute(paths["attempt"], f"{name}.attempt")
    config_path = _artifact(root, paths["config"])
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    binding_path = _artifact(root, f"{name}/binding.json")
    binding = _json(binding_path)
    receipt = _json(_artifact(root, f"{name}/receipt.json"))
    exact = _json(_artifact(root, f"{name}-exact-complete.json"))
    _require(binding["arm"] == receipt["arm"] == name, f"Wrong arm for {root}")
    _require(
        binding["config_sha256"] == sha256(config_path), f"{name} resolved config digest differs from the run binding"
    )
    _require(binding["source_sha256"] == _json(_artifact(root, "source-seal.json")), f"{name} source seal differs")
    _require(
        binding["owner_token"]
        and binding["owner_token"] == receipt["owner_token"] == receipt["cleanup"]["owner_token"],
        f"{name} completion and cleanup belong to a different attempt",
    )
    _require(
        receipt["status"] == "entry_completed"
        and receipt["passed"] is True
        and receipt["natural_training_completed"] is True
        and type(receipt["entry_exit_code"]) is int
        and receipt["entry_exit_code"] == 0
        and receipt["training_progress"]["completed_rounds"] == rounds
        and receipt["cleanup"]["passed"] is True
        and receipt["cleanup"]["remaining"] == []
        and receipt["collection"]["complete"] is True
        and exact["passed"] is True,
        f"{name} lacks natural completion, full capture or cleanup for all {rounds} rounds",
    )
    preflight = _json(_artifact(root, "render-preflight/status.json"))
    devices = binding["allocation"]
    _require(
        devices == receipt["allocation"] == preflight["allocation"]
        and preflight["job_id"] == binding["job_id"]
        and preflight["host"] == binding["host"]
        and preflight["render_admission_passed"] is True
        and [device["logical"] for device in devices] == list(range(DEVICES))
        and len({UUID(device["uuid"].removeprefix("GPU-")) for device in devices}) == DEVICES
        and all(device["name"] for device in devices),
        f"{name} lacks its actual four-device render admission",
    )
    runner = config["runner"]
    _require(
        runner["max_epochs"] == rounds
        and runner["max_steps"] == -1
        and not any(runner.get(key) for key in ("only_eval", "resume_dir", "ckpt_path")),
        f"{name} config is not the uninterrupted {rounds}-round online recipe",
    )
    for split in ("train", "eval"):
        env = config["env"][split]
        _require(
            env["init_params"]["id"] == TASK.split("/")[1] and env["env_type"] == "maniskill_rlt",
            f"{name} {split} config uses a different task",
        )
    return Attempt(name, root, config_path, config, binding, sha256(binding_path), receipt, exact)


def _common_recipe(config: dict) -> dict:
    """Compare resolved training inputs while admitting the two registered implementations."""
    result = deepcopy(
        {
            key: config[key]
            for key in (
                "env",
                "actor",
                "rollout",
                "runner",
                "algorithm",
                "cluster",
                "weight_syncer",
                "reward",
                "critic",
            )
        }
    )
    result["env"].pop("backend", None)
    result["algorithm"].pop("name", None)
    result["runner"].pop("per_worker_log_path", None)
    for key in ("log_path", "experiment_name"):
        result["runner"]["logger"].pop(key)
    for side in ("train", "eval"):
        result["env"][side]["video_cfg"].pop("video_base_dir", None)
    for key in ("actor", "rollout"):
        model = result[key]["model"]
        model.pop("model_type")
        model.pop("native_actor", None)
    del result["rollout"]["rlt_feature_model"]
    return result


def _binding_input(path: Path, expected: str) -> dict:
    path = path.resolve(strict=True)
    _require(path.is_file(), f"Expected a sealed input file: {path}")
    digest = sha256(path)
    _require(digest == expected, f"Input digest differs from the frozen run: {path}")
    return {"realpath": str(path), "sha256": digest}


def _portable_manifest(enactive: Attempt) -> dict:
    feature = enactive.config["rollout"]["rlt_feature_model"]
    _require(
        feature["model_type"] == "enactive_rlt_features"
        and feature["compute_contract"] == "checkpoint_selective_no_autocast"
        and feature["compute_precision"] == "checkpoint"
        and feature["parameter_precision"] == "auto"
        and enactive.config["model"]["model_path"] == feature["model_path"],
        "Unexpected Enactive feature model, path or compute contract",
    )
    manifest = enactive.config["contract"]["feature"]["files"]
    _require(
        {"config.json", "normalization.json", "checkpoint_manifest.json"} <= manifest.keys()
        and any(name.endswith(".safetensors") for name in manifest)
        and all(Path(name).name == name for name in manifest),
        "Enactive feature receipt must seal normalization, configuration and weights",
    )
    return manifest


def _inputs(spec: dict, native: Attempt, enactive: Attempt) -> dict:
    receipt_path = _absolute(spec["native_control_receipt"], "native_control_receipt")
    control = _json(receipt_path)
    receipt_digest = sha256(receipt_path)
    _require(
        control["source"]["commit"] == PIN
        and control["source"]["clean"] is True
        and control["task"] == TASK
        and control["stage"] == "stage2"
        and control["config_resolved"] is True
        and all(receipt_digest in arm.binding["source_sha256"].values() for arm in (native, enactive)),
        "Native control receipt is not sealed by both attempts for the clean pinned RLinf task",
    )
    _require(
        not (delta := _difference(_common_recipe(native.config), _common_recipe(enactive.config))),
        f"Resolved Stage 2 recipes differ: {delta}",
    )
    feature = native.config["rollout"]["rlt_feature_model"]
    _require(
        feature["model_type"] == "openpi_rlinf"
        and control["inputs"]["model"]["path"] == feature["model_path"]
        and control["inputs"]["norm_stats"]["path"] == feature["openpi_data"]["norm_stats_path"],
        "Configured feature inputs differ from their frozen binding",
    )
    native_root = _absolute(spec["arms"]["native"]["feature_checkpoint"], "native.feature_checkpoint")
    enactive_root = _absolute(spec["arms"]["enactive"]["feature_checkpoint"], "enactive.feature_checkpoint")
    native_manifest = control["inputs"]["model"]["files"]
    _require(
        len(native_manifest) == 1 and Path(native_manifest[0]["path"]).name == "full_weights.pt",
        "The native feature receipt must seal full_weights.pt",
    )
    native_norm = _absolute(spec["native_normalization"], "native_normalization")
    native_stats = _json(native_norm)["norm_stats"]
    portable_norm = enactive_root / "normalization.json"
    portable_stats = _json(portable_norm)
    for key in ("state", "actions"):
        for stat in ("mean", "std", "q01", "q99"):
            _require(native_stats[key][stat] == portable_stats[key][stat], f"Normalization differs: {key}.{stat}")
    return {
        "native_control": {"realpath": str(receipt_path), "sha256": receipt_digest, "commit": PIN},
        "native_normalization": _binding_input(native_norm, control["inputs"]["norm_stats"]["files"][0]["sha256"]),
        "native_feature": _binding_input(native_root / "full_weights.pt", native_manifest[0]["sha256"]),
        "enactive_feature": {
            name: _binding_input(enactive_root / name, digest) for name, digest in _portable_manifest(enactive).items()
        },
    }


def _startup(arm: Attempt) -> str:
    """Bind the observed once-only startup applications to this attempt and the reference."""
    common = arm.receipt["initial_state_control"]
    environment = common["environment_initial_control"]
    observer_binding_sha256 = hashlib.sha256(
        json.dumps({**arm.binding, "binding_file_sha256": arm.binding_sha256}, sort_keys=True).encode()
    ).hexdigest()
    reference = None
    for scope, group, expected in (
        ("initial-state-control", common, {("learner", 0)} | {("rollout", rank) for rank in range(DEVICES)}),
        ("environment-initial-control", environment, {("env", rank) for rank in range(DEVICES)}),
    ):
        path = _artifact(arm.root, f"{scope}/manifest.json")
        manifest, digest = _json(path), sha256(path)
        _require(manifest["allocation"] == arm.binding["allocation"], f"{arm.name} {scope} allocation differs")
        if scope == "initial-state-control":
            manifest_config = manifest["configs"]["enactive" if arm.name == "enactive" else "native_replay"]
        else:
            manifest_config = manifest["candidate_config"]
        _require(manifest_config["sha256"] == arm.binding["config_sha256"], f"{arm.name} {scope} config differs")
        ref = manifest["reference_binding_file_sha256"]
        _require(reference in (None, ref), f"{arm.name} startup manifests refer to different RLinf attempts")
        reference = ref
        applications = group["applications"]
        _require(
            group["passed"] is True
            and group["complete"] is True
            and group["failures"] == []
            and len(applications) == len(expected)
            and {(row["role"], row["rank"]) for row in applications} == expected,
            f"{arm.name} {scope} does not cover all ranks",
        )
        receipt_dir = "control-receipts" if scope == "initial-state-control" else "environment-control-receipts"
        for row in applications:
            worker_dir = f"{arm.name}/{receipt_dir}/process-{int(row['pid'])}"
            state = _json(_artifact(arm.root, f"{worker_dir}/state.json"))
            applied = _json(_artifact(arm.root, f"{worker_dir}/application.json"))
            _require(
                state == row
                and all(
                    row[key] == applied[key]
                    for key in ("rank", "application_count", "candidate_binding_sha256", "manifest_sha256")
                )
                and row["manifest_sha256"] == digest
                and row["candidate_binding_sha256"] == observer_binding_sha256
                and row["reference_binding_sha256"] == manifest["reference_binding_sha256"]
                and row["application_count"] == 1
                and row["complete"] is True,
                f"{arm.name} {scope} application is incomplete or belongs to another attempt",
            )
            if scope == "initial-state-control":
                expected_rng = (
                    manifest["rollout_ranks"][str(row["rank"])]["reference_rng_digest"]
                    if row["role"] == "rollout"
                    else manifest["reference_rng_digest"]["learner"]
                )
                _require(
                    row["cpu_fixture"] is False
                    and row["later_application_count_unchanged"] is True
                    and row["rng_applied"] == applied["rng_applied"] == expected_rng,
                    f"{arm.name} startup RNG differs at {worker_dir}",
                )
            else:
                expected_rng = manifest["per_rank"][str(row["rank"])]["reference_rng_digest"]
                _require(
                    row["application"] == applied["application"]
                    and row["application"]["rng_applied"] == expected_rng
                    and row["later_restorations"] == 0,
                    f"{arm.name} environment RNG differs at {worker_dir}",
                )
    return reference


def _budget(schedule: list[dict], config: dict) -> list[dict[str, int]]:
    """Independently derive the learner budget from native global counters."""
    algorithm = config["algorithm"]
    settings = algorithm["rlt_schedule"]
    minimum = settings.get("warmup_min_size", algorithm["replay_buffer"]["min_buffer_size"])
    every_t = settings.get("train_every_transitions", 0)
    every_e = settings.get("train_every_episodes", 0)
    epoch = algorithm["update_epoch"]
    cap = settings.get("max_updates_per_train_step", 0)
    warmup = settings.get("warmup_post_collect_updates", 0)
    ratio = algorithm["critic_actor_ratio"]
    _require(settings["enable"] and epoch > 0 and ratio > 0, "Invalid Stage 2 schedule parameters")
    baseline = None
    step = 0
    budget = []
    for round_number, row in enumerate(schedule, 1):
        metrics = row["metrics"]
        transitions = int(metrics["rlt/global_total_transitions_added"])
        episodes = int(metrics["rlt/global_total_episodes_added"]) if every_e else 0
        if baseline is None and metrics["rlt/global_min_replay_size"] >= minimum:
            baseline = (transitions, episodes)
        updates = 0
        if baseline is not None:
            since_t = max(0, transitions - baseline[0])
            since_e = max(0, episodes - baseline[1])
            cycles = max(since_t // every_t if every_t else 0, since_e // every_e if every_e else 0)
            if not (every_t or every_e):
                cycles = since_t
            updates = max(0, warmup + cycles * epoch - step)
            if cap > 0:
                updates = min(updates, cap)
        _require(
            row["update_step"] == step and row["updates_to_run"] == updates,
            f"Stage 2 schedule differs from the independent update budget at round {round_number}",
        )
        budget.append({"critic": updates, "actor": sum(i % ratio == 0 for i in range(step, step + updates))})
        step += updates
    return budget


def _expected_counts(budget: list[dict[str, int]], config: dict) -> dict[str, int]:
    critic, actor = (sum(row[name] for row in budget) for name in ("critic", "actor"))
    global_batch = config["actor"]["global_batch_size"]
    microbatches, remainder = divmod(global_batch, config["actor"]["micro_batch_size"])
    _require(not remainder and microbatches > 0, "Invalid single-learner microbatch count")
    target = len(range(0, critic, config["algorithm"].get("target_update_freq", 1)))
    return {
        "update/after": critic,
        "replay/after": critic,
        "qf_optimizer/after-step": critic,
        "optimizer/after-step": actor,
        "forward_critic/after": critic * microbatches,
        "forward_actor/after": actor * microbatches,
        "clip/after": critic + actor,
        "target/after": target,
        "qf_lr_scheduler/after": critic,
        "lr_scheduler/after": actor,
    }


def _compare_streams(left: Path, right: Path, *, exact: bool, prefix: Path | None = None) -> tuple[list[dict], dict]:
    """Parse equal lines once and retain only the schedule, counters and first difference."""
    counts: Counter = Counter()
    digest, prefix_digest = hashlib.sha256(), hashlib.sha256()
    schedule = []
    loss_events = loss_values = prefix_records = total = 0
    label = "event" if exact else "round"
    with ExitStack() as stack:
        native, enactive = (stack.enter_context(path.open("rb")) for path in (left, right))
        reference = stack.enter_context(prefix.open("rb")) if prefix is not None else None
        for total, (line, other_line) in enumerate(zip_longest(native, enactive), 1):
            _require(
                line is not None and other_line is not None,
                f"Stage 2 stream lengths differ at {label} {total}: {left}, {right}",
            )
            row = _record(line, left, total)
            if line != other_line:
                other = _record(other_line, right, total)
                loss_delta = _difference(_losses(row), _losses(other), "loss") if exact else None
                delta = _difference(row.get("leaves"), other.get("leaves"), "leaves") if exact else None
                delta = loss_delta or delta or _difference(row, other) or {"field": "serialized_record"}
                raise ValueError(
                    f"Stage 2 first difference at {label} {total} ({row.get('event', 'schedule')}): {delta}"
                )
            digest.update(line)
            if reference is not None and (original_line := reference.readline()):
                _require(line == original_line, f"Recovered RLinf differs from its original prefix at {label} {total}")
                prefix_digest.update(original_line)
                prefix_records += 1
            if exact:
                _require(
                    type(row["index"]) is int and row["index"] == total - 1,
                    f"Stage 2 event index is not contiguous at line {total}",
                )
                _require(
                    isinstance(row["leaves"], dict) and row["leaves"] and re.fullmatch("[0-9a-f]{64}", row["sha256"]),
                    f"Invalid exact observation at event {total}",
                )
                counts[row["event"]] += 1
                if losses := _losses(row):
                    loss_events += 1
                    loss_values += len(losses)
                _require(
                    row["event"] not in MICROBATCH_LOSSES or losses, f"Missing {row['event']} loss at event {total}"
                )
                _require(
                    row["event"] != "update/after" or "$/str:'metrics'/str:'sac/critic_loss'" in losses,
                    f"Missing update critic loss at event {total}",
                )
            else:
                schedule.append(row)
        _require(
            reference is None or prefix_records > 0 and not reference.read(1),
            f"Recovered RLinf does not cover the original {label} stream",
        )
    return schedule, {
        "records": total,
        "sha256": digest.hexdigest(),
        "counts": dict(counts),
        "loss_events": loss_events,
        "loss_values": loss_values,
        "original_prefix_records": prefix_records,
        "original_prefix_sha256": prefix_digest.hexdigest() if prefix else None,
    }


def _losses(row: dict) -> dict:
    leaves = row.get("leaves", {})
    event = row.get("event")
    if event in MICROBATCH_LOSSES:
        key = MICROBATCH_LOSSES[event]
        return {key: leaves[key]} if key in leaves else {}
    if event == "update/after":
        return {key: leaves[key] for key in UPDATE_LOSSES & leaves.keys()}
    return {}


def _keyed_replay(arm: Attempt, rounds: int) -> None:
    root = arm.observation / "keyed-replay"
    for index in range(rounds):
        keys = [["matched-replay-v1", index, rank, 0] for rank in range(DEVICES)]
        for role, rank in [("actor", 0), *(("env", rank) for rank in range(DEVICES))]:
            path = root / f"{role}-{rank}-round-{index}.json"
            row = _json(path)
            _require(
                row["role"] == role
                and row["rank"] == rank
                and row["round"] == index
                and row["complete"] is True
                and (row["received"] == DEVICES and row["keys"] == keys if role == "actor" else row["emissions"] == 1),
                f"Invalid keyed replay evidence: {path}",
            )


def _checkpoint(arm: Attempt, rounds: int) -> tuple[Path, dict]:
    experiment = arm.config["runner"]["logger"]["experiment_name"]
    _require(Path(experiment).name == experiment, f"Invalid experiment name: {experiment}")
    path = (arm.root / "results" / experiment / "checkpoints" / f"global_step_{rounds}" / "actor").resolve(strict=True)
    _require(path.is_relative_to(arm.root), f"Final checkpoint is outside the attempt: {path}")
    names = CHECKPOINT_FILES + (("enactive-schedule-rank-0.pt",) if arm.name == "enactive" else ())
    files = {}
    for name in names:
        file = _artifact(path, name)
        _require(file.stat().st_size > 0, f"Empty checkpoint file: {file}")
        files[name] = sha256(file)
    replay = (path / "sac_components/replay_buffer/rank_0").resolve(strict=True)
    _require(replay.is_relative_to(path), f"Replay directory is outside the final checkpoint: {replay}")
    meta = _json(replay / "metadata.json")
    index_path = replay / "trajectory_index.json"
    index = _json(index_path)
    ids, entries = index["trajectory_id_list"], index["trajectory_index"]
    _require(
        0 < meta["size"] == len(ids) == len(entries) and {str(i) for i in ids} == entries.keys(),
        f"Invalid replay index at {replay}",
    )
    fmt = meta["trajectory_format"]
    window = arm.config["algorithm"]["replay_buffer"]["sample_window_size"]
    _require(fmt in {"pt", "pkl"} and type(window) is int and window > 0, f"Invalid replay format/window at {replay}")
    retained = {f"trajectory_{i}_{entries[str(i)]['model_weights_id']}.{fmt}" for i in ids[-window:]}
    with os.scandir(replay) as directory:
        missing = retained - {entry.name for entry in directory if entry.name in retained and entry.is_file()}
    _require(not missing, f"Replay checkpoint is missing {len(missing)} retained trajectory shards: {replay}")
    return path, {
        "realpath": str(path),
        "files_sha256": files,
        "replay": meta,
        "replay_index_sha256": sha256(index_path),
        "cached_shards": len(retained),
    }


def _canonical_weights(checkpoint: Path, relative: str, arm: str, fixed_std: float) -> dict:
    import torch

    expected_buffers = {
        "native": {"action_scale": 1, "action_bias": 0},
        "enactive": {
            "actor.encoding.scale": 1,
            "actor.encoding.center": 0,
            "actor.encoding.source_to_robot_scale": 1,
            "actor.encoding.source_to_robot_offset": 0,
        },
    }
    weights = torch.load(checkpoint / relative, map_location="cpu", weights_only=True)
    for key, value in expected_buffers[arm].items():
        _require(key in weights and bool(torch.all(weights.pop(key) == value)), f"Invalid {arm} buffer {key}")
    if arm == "enactive":
        std = weights.pop("actor.action_std")
        _require(bool(torch.all(std == fixed_std)), "Stage 2 checkpoint action_std differs")
    canonical = {key.removeprefix("actor."): value for key, value in weights.items()}
    _require(len(canonical) == len(weights) == 38, f"Invalid {arm} parameter inventory: {relative}")
    return canonical


def _common_weights(checkpoints: dict[str, Path], fixed_std: float) -> dict[str, int]:
    import torch

    results = {}
    for relative in CHECKPOINT_FILES[2:]:
        left, right = (_canonical_weights(checkpoints[name], relative, name, fixed_std) for name in ARMS)
        _require(left.keys() == right.keys(), f"Different parameter inventory: {relative}")
        for key, a in left.items():
            b = right[key]
            _require(
                a.shape == b.shape
                and a.dtype == b.dtype
                and torch.equal(
                    a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)
                ),
                f"Final checkpoint parameter differs: {relative} {key}",
            )
        results[relative] = len(left)
    return results


def _evaluation(arm: Attempt, rounds: int) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = sorted((arm.root / "results/tensorboard").glob("events.out.tfevents.*"))
    _require(len(events) == 1, f"Expected one complete TensorBoard event file for {arm.name}")
    source = _artifact(arm.root, str(events[0].relative_to(arm.root)))
    accumulator = EventAccumulator(str(source), size_guidance={"scalars": 0}, purge_orphaned_data=False)
    accumulator.Reload()
    tags = {tag for tag in accumulator.Tags()["scalars"] if tag.startswith("eval/")}
    _require(
        {"eval/success_once", "eval/reward", "eval/return", "eval/num_trajectories"} <= tags,
        f"Incomplete evaluation metrics for {arm.name}",
    )
    interval = arm.config["runner"]["val_check_interval"]
    _require(0 < interval <= rounds, f"Invalid evaluation interval for {arm.name}")
    expected_steps = list(range(interval, rounds + 1, interval))
    evaluations = {}
    for tag in sorted(tags):
        rows = accumulator.Scalars(tag)
        _require(
            [row.step + 1 for row in rows] == expected_steps and all(math.isfinite(row.value) for row in rows),
            f"Incomplete {arm.name} evaluation coverage for {tag}",
        )
        evaluations[tag] = [row.value for row in rows]
    return {"file_sha256": sha256(source), "rounds": expected_steps, "scalars": evaluations}


def verify_alignment(spec: dict, *, expected_rounds: int = ROUNDS) -> dict:
    """Verify original artifacts. The input spec only locates evidence."""
    _require(
        spec.get("schema") == SCHEMA,
        "Expected a continuous Stage 2 evidence spec; the former online-reset receipt is diagnostic only",
    )
    _require(
        spec.get("task") == TASK and spec.get("rounds") == expected_rounds,
        f"Expected {expected_rounds} rounds on {TASK}",
    )
    native, enactive = (_load_attempt(arm, spec["arms"][arm], expected_rounds) for arm in ARMS)
    _require(
        native.root != enactive.root and native.binding_sha256 != enactive.binding_sha256,
        "Stage 2 evidence must name independent attempts",
    )
    _require(
        [item["name"] for item in native.binding["allocation"]]
        == [item["name"] for item in enactive.binding["allocation"]],
        "Stage 2 device models differ",
    )
    reference = _startup(enactive)
    original = None
    if reference != native.binding_sha256:
        _require(_startup(native) == reference, "The recovered native and Enactive startup references differ")
        original = _absolute(spec["original_reference"], "original_reference")
        _require(
            sha256(_artifact(original, "binding.json")) == reference,
            "Recovered reference belongs to a different original native attempt",
        )

    schedule, schedules = _compare_streams(
        native.stream(SCHEDULE),
        enactive.stream(SCHEDULE),
        exact=False,
        prefix=_artifact(original, f"observation/{SCHEDULE}") if original else None,
    )
    _require(len(schedule) == expected_rounds, f"Stage 2 schedule does not contain {expected_rounds} rounds")
    budget = _budget(schedule, native.config)
    expected = _expected_counts(budget, native.config)
    _require(all(expected.values()), "Stage 2 did not exercise every learner boundary")
    all_counts = {**expected, **{event.replace("/after", "/before"): count for event, count in expected.items()}}
    _, updates = _compare_streams(
        native.stream(UPDATES),
        enactive.stream(UPDATES),
        exact=True,
        prefix=_artifact(original, f"observation/{UPDATES}") if original else None,
    )
    _require(updates["counts"] == all_counts, "Stage 2 observed events do not cover the independent schedule budget")
    for arm in (native, enactive):
        capture = arm.exact
        _require(
            capture["counts"] == updates["counts"]
            and capture["expected_counts"] == expected
            and capture["events"] == updates["records"]
            and capture["stream_sha256"] == updates["sha256"]
            and capture["schedule_budgets"] == budget,
            f"{arm.name} exact completion receipt differs from the observed streams",
        )
        _keyed_replay(arm, expected_rounds)
    if original:
        prefix_budget = _expected_counts(budget[: schedules["original_prefix_records"]], native.config)
        _require(
            updates["original_prefix_records"] == 2 * sum(prefix_budget.values()),
            "Original reference's update stream stops at a different boundary from its schedule",
        )

    inputs = _inputs(spec, native, enactive)
    checkpoint_evidence = {arm.name: _checkpoint(arm, expected_rounds) for arm in (native, enactive)}
    checkpoints = {name: evidence[1] for name, evidence in checkpoint_evidence.items()}
    _require(
        checkpoints["native"]["replay"] == checkpoints["enactive"]["replay"]
        and checkpoints["native"]["replay_index_sha256"] == checkpoints["enactive"]["replay_index_sha256"],
        "Final replay checkpoint metadata/index differs",
    )
    common_weights = _common_weights(
        {name: evidence[0] for name, evidence in checkpoint_evidence.items()},
        native.config["actor"]["model"]["fixed_std"],
    )
    evaluation = {arm.name: _evaluation(arm, expected_rounds) for arm in (native, enactive)}
    delta = _difference(evaluation["native"]["scalars"], evaluation["enactive"]["scalars"], "evaluation")
    _require(delta is None, f"Stage 2 reported evaluation metrics differ: {delta}")
    return {
        "passed": True,
        "schema": SCHEMA,
        "task": TASK,
        "rounds": expected_rounds,
        "inputs": inputs,
        "arms": {
            arm.name: {
                "root": str(arm.root),
                "resolved_config": str(arm.config_path),
                "config_sha256": arm.binding["config_sha256"],
                "binding_sha256": arm.binding_sha256,
                "job_id": arm.binding["job_id"],
                "host": arm.binding["host"],
                "allocation": arm.binding["allocation"],
                "checkpoint": checkpoints[arm.name],
            }
            for arm in (native, enactive)
        },
        "schedule": schedules,
        "updates": updates,
        "critic_updates": expected["qf_optimizer/after-step"],
        "actor_updates": expected["optimizer/after-step"],
        "final_common_parameters": common_weights,
        "evaluation": evaluation,
        "original_reference_binding_sha256": reference,
    }
