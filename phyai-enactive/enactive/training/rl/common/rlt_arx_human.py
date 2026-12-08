"""Bind independent kinesthetic samples to native ARX RLT replay."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from enactive.data.dagger.arx_correction import (
    actor_closure_targets,
    correction_observation,
    correction_windows,
    read_correction,
    validate_gripper_closure,
)
from enactive.data.dagger.arx_recording import RECORDING_SCHEMA, capture_digest, recording_episode_id
from enactive.modeling.models.common.rlt_action import RLTActionEncoding


HUMAN_REPLAY_SCHEMA = "arx_kinesthetic_ac_v1"
HUMAN_ACTION_SEMANTICS = "next_measured_position_proxy_v1"
HUMAN_CAPTURE_DIR = "human_raw"


def human_replay_contract(critic: dict, bc: dict, encoding: dict) -> dict:
    """Resolve the opt-in persisted replay identity for both learning targets."""
    # Older recipes explicitly asserted these fixed properties of a retained correction.
    if not isinstance(critic, dict) or set(critic) - {"action_semantics"} or critic.get(
        "action_semantics", HUMAN_ACTION_SEMANTICS,
    ) != HUMAN_ACTION_SEMANTICS:
        raise ValueError(f"ARX human Critic requires action_semantics={HUMAN_ACTION_SEMANTICS}")
    if not isinstance(bc, dict) or set(bc) - {"enabled", "gripper_closure"} or bc.get("enabled", True) is not True:
        raise ValueError("ARX human Critic requires training.human_bc.enabled=true")
    closure = bc.get("gripper_closure")
    if "gripper_closure" in bc:
        closure = validate_gripper_closure(closure, encoding)
    return {"schema": HUMAN_REPLAY_SCHEMA, "action_semantics": HUMAN_ACTION_SEMANTICS, "gripper_closure": closure}


def valid_authority(authority: Any, episode_id: int, generation: int) -> bool:
    return (
        isinstance(authority, dict)
        and authority.get("schema") == "leased_executor_v1"
        and bool(authority.get("executor_id"))
        and bool(authority.get("lease_id"))
        and type(episode_id) is int
        and authority.get("episode_id") == episode_id
        and type(generation) is int
        and authority.get("generation") == generation
    )


def paired_handback(teaching: dict, handback: dict, hardware_episode: int) -> bool:
    before, after = teaching.get("execution_authority"), handback.get("execution_authority")
    first, last = teaching.get("control_generation"), handback.get("control_generation")
    return (
        teaching.get("teaching") is True
        and handback.get("teaching") is False
        and teaching.get("episode_id") == handback.get("episode_id") == hardware_episode
        and valid_authority(before, hardware_episode, first)
        and valid_authority(after, hardware_episode, last)
        and before["lease_id"] == after["lease_id"]
        and before["executor_id"] == after["executor_id"]
        and last > first
    )


def human_terminal_proof(receipt: dict, handback: dict) -> bool:
    event, proof = receipt.get("event"), receipt.get("terminal_evidence")
    if (
        not isinstance(event, dict) or event.get("schema") != "rlt_end_event_v1" or not event.get("event_id")
        or not isinstance(proof, dict) or event.get("episode_id") != handback.get("episode_id")
        or handback.get("teaching") is not False
    ):
        return False
    sensors = proof.get("sensor_received_at")
    values = tuple(proof.get(key) for key in (
        "requested_at", "captured_at", "handback_completed_at", "end_requested_at", "age_limit_s", "skew_limit_s",
    ))
    if not isinstance(sensors, list) or len(sensors) != 5 or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in (*values, *sensors)
    ):
        return False
    requested, captured, completed, ended, age, skew = values
    return (
        completed == handback.get("completed_at")
        and requested >= max(completed, ended)
        and 0 < age <= 0.2 and 0 < skew <= 0.05
        and min(sensors) > requested and max(sensors) <= captured
        and captured - min(sensors) <= age and max(sensors) - min(sensors) <= skew
    )


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"Invalid ARX recording receipt {path.name}")
    return value


def _segment_evidence(root: Path, metadata: dict, manifest: dict) -> tuple[Path, dict]:
    name = manifest.get("segment")
    if (
        not isinstance(name, str) or Path(name).name != name or not name.startswith("correction_")
        or manifest.get("schema") != "rlt_independent_hdf5_segment_v1"
        or manifest.get("owner") != metadata["episode_uuid"]
        or not manifest.get("capture_id")
    ):
        raise ValueError("Invalid ARX independent capture manifest identity")
    segment = root / name
    if segment.is_symlink() or _read_json(segment / "recording_manifest.json") != manifest:
        raise ValueError("ARX independent recording manifest changed")
    boundary = _read_json(segment / "external_recording.json")
    start = _read_json(segment / "recording.json")
    receipt, teaching, handback = (boundary.get(key) for key in ("receipt", "control_context", "handback"))
    recording_id = recording_episode_id(metadata["episode_uuid"], name)
    if (
        boundary.get("segment") != name
        or boundary.get("episode_id") != recording_id or manifest.get("source_episode_id") != recording_id
        or boundary.get("capture_id") != manifest["capture_id"]
        or start.get("session_id") != metadata["episode_uuid"] or start.get("segment_id") != name
        or start.get("training_episode_id") != metadata["episode_uuid"] or start.get("data_route") != "rlt"
        or any(start.get(key) != metadata[key] for key in ("run_id", "checkpoint", "instruction", "hardware_episode_id"))
        or not isinstance(receipt, dict) or receipt.get("episode_id") != recording_id
        or receipt.get("boundary_closed") is not True or receipt.get("keep") is not True or receipt.get("capture_failed")
        or not isinstance(teaching, dict) or not isinstance(handback, dict)
        or teaching.get("run_id") != metadata["run_id"]
        or not paired_handback(teaching, handback, metadata["hardware_episode_id"])
    ):
        raise ValueError("ARX recording lacks a paired retained teaching and handback boundary")
    archive = segment / "recording.hdf5"
    if archive.is_symlink() or capture_digest(archive) != manifest.get("hdf5_sha256"):
        raise ValueError("ARX retained recording changed")
    return archive, boundary


def _recording_session(root: Path, episode_uuid: str, environment_episode: str) -> dict:
    metadata = _read_json(root / "session.json")
    if (
        metadata.get("schema") != RECORDING_SCHEMA
        or metadata.get("episode_uuid") != episode_uuid
        or type(metadata.get("hardware_episode_id")) is not int
        or str(metadata["hardware_episode_id"]) != environment_episode
    ):
        raise ValueError("ARX recording belongs to a different journal episode")
    return metadata


def recorded_windows(
    root: Path, *, episode_uuid: str, environment_episode: str, chunk_size: int, closure: dict | None,
) -> Iterator[tuple[dict, dict, dict]]:
    """Yield measured window contents and the two acquisition observations."""
    import h5py

    metadata = _recording_session(root, episode_uuid, environment_episode)
    complete = _read_json(root / "independent_capture.json")
    if {key: complete.get(key) for key in metadata} != metadata:
        raise ValueError("ARX recording archive and session identity differ")
    seen = set()
    for manifest in complete["segments"]:
        archive, boundary = _segment_evidence(root, metadata, manifest)
        teaching = boundary["control_context"]
        generation = teaching["control_generation"]
        if generation in seen:
            raise ValueError("Multiple ARX corrections claim the same teaching generation")
        seen.add(generation)
        with h5py.File(archive, "r") as capture:
            samples = read_correction(capture, metadata=metadata, manifest=manifest)
            valid = samples.valid_steps()
            targets = actor_closure_targets(samples, closure, boundary["initial_targets"], valid)
            endpoint = None
            endpoint_frame = None
            for start, stop in correction_windows(valid, chunk_size):
                current = endpoint if endpoint_frame == start else None
                if current is None:
                    current = correction_observation(capture, samples, start, metadata, control_generation=generation)
                endpoint = correction_observation(capture, samples, stop, metadata, control_generation=generation)
                endpoint_frame = stop
                capture_id = manifest["capture_id"]
                yield ({
                    "source": "human",
                    "q_eligible": True,
                    "result_id": f"human:{boundary['episode_id']}:{start}:{stop}",
                    "execution_authority": teaching["execution_authority"],
                    "valid_count": stop - start,
                    "truncated": False,
                    "measured_qpos_after_steps": samples.qpos[start + 1 : stop + 1].copy(),
                    "actor_bc_robot": targets[start:stop].copy(),
                    "feedback_after": samples.qpos[stop].copy(),
                    "human_evidence": {
                        "schema": HUMAN_REPLAY_SCHEMA,
                        "action_semantics": HUMAN_ACTION_SEMANTICS,
                        "episode_uuid": episode_uuid,
                        "segment": manifest["segment"],
                        "capture_id": capture_id,
                        "archive_sha256": manifest["hdf5_sha256"],
                        "handback": boundary["handback"],
                        "start_frame": start,
                        "end_frame": stop,
                        "final_frame": len(samples.qpos) - 1,
                        "start_source_ns": current["reference_source_ns"],
                        "end_source_ns": endpoint["reference_source_ns"],
                    },
                }, current, endpoint)


async def materialize_human_rows(
    root: Path,
    *,
    episode_uuid: str,
    environment_episode: str,
    outcome: str,
    policy_version: int,
    actor: dict,
    contract: dict,
    features_for: Callable[[dict], Awaitable[dict]],
) -> list[dict]:
    """Use the existing frozen rollout worker after collection and lease release."""
    if outcome not in {"success", "failure"}:
        return []
    encoding = RLTActionEncoding(int(actor["action_dim"]), actor["action_encoding"])
    rows = []
    features: dict[tuple[int, int], dict] = {}
    for row, current, endpoint in recorded_windows(
        root, episode_uuid=episode_uuid, environment_episode=environment_episode,
        chunk_size=actor["chunk_size"], closure=contract["gripper_closure"],
    ):
        for name, raw in (("obs", current), ("next_obs", endpoint)):
            key = raw["control_generation"], raw["reference_source_ns"]
            if key not in features:
                reply = await features_for(raw)
                if reply["policy_version"] != policy_version:
                    raise ValueError("Frozen rollout policy version changed during ARX human replay")
                obs = reply["obs"]
                if not torch.equal(obs["proprio"].detach().float().cpu()[0], torch.from_numpy(raw["proprio_state"])):
                    raise ValueError("ARX frozen features do not match the recorded observation pose")
                features[key] = obs
            row[name] = features[key]
        prefix = row["obs"]["proprio"].detach().float().cpu()
        td = encoding.encode_robot(torch.from_numpy(row["measured_qpos_after_steps"])[None], prefix)
        bc = encoding.encode_robot(torch.from_numpy(row["actor_bc_robot"])[None], prefix)
        if encoding.output_activation == "tanh" and not bool(
            (td.abs() <= 1 + 1e-6).all() and (bc.abs() <= 1 + 1e-6).all()
        ):
            # Never clip labels or transfer a terminal reward to an earlier window.
            continue
        rows.append(row)
    return rows


def validate_human_journal_rows(directory: Path, rows: list[dict], metadata: dict) -> None:
    """Rebind cached labels and endpoints to their retained raw measurements at ingest."""
    import h5py

    root = directory / HUMAN_CAPTURE_DIR / directory.name
    session = _recording_session(root, directory.name, metadata["environment_episode_id"])
    contract = metadata["human_critic"]
    by_segment: dict[str, list[dict]] = {}
    for row in rows:
        evidence = row["human_evidence"]
        if evidence.get("episode_uuid") != directory.name or evidence.get("schema") != HUMAN_REPLAY_SCHEMA:
            raise ValueError("ARX human replay lacks the journal's capture identity")
        name = evidence["segment"]
        if Path(name).name != name or not name.startswith("correction_"):
            raise ValueError("Invalid ARX human replay segment name")
        by_segment.setdefault(name, []).append(row)
    for name, windows in by_segment.items():
        manifest = _read_json(root / name / "recording_manifest.json")
        archive, boundary = _segment_evidence(root, session, manifest)
        with h5py.File(archive, "r") as capture:
            samples = read_correction(capture, metadata=session, manifest=manifest)
        valid = samples.valid_steps()
        spans = set(correction_windows(valid, metadata["human_chunk_size"]))
        targets = actor_closure_targets(samples, contract["gripper_closure"], boundary["initial_targets"], valid)
        for row in windows:
            evidence = row["human_evidence"]
            start, stop = evidence["start_frame"], evidence["end_frame"]
            if (
                (start, stop) not in spans
                or evidence.get("action_semantics") != HUMAN_ACTION_SEMANTICS
                or evidence.get("capture_id") != manifest["capture_id"]
                or evidence.get("archive_sha256") != manifest["hdf5_sha256"]
                or evidence.get("handback") != boundary["handback"]
                or evidence.get("final_frame") != len(samples.qpos) - 1
                or evidence.get("start_source_ns") != int(samples.reference_ns[start])
                or evidence.get("end_source_ns") != int(samples.reference_ns[stop])
                or row["execution_authority"] != boundary["control_context"]["execution_authority"]
                or row["result_id"] != f"human:{boundary['episode_id']}:{start}:{stop}"
                or row["valid_count"] != stop - start
                or not np.array_equal(row["measured_qpos_after_steps"], samples.qpos[start + 1 : stop + 1])
                or not np.array_equal(row["actor_bc_robot"], targets[start:stop])
                or not np.array_equal(row["feedback_after"], samples.qpos[stop])
                or not np.array_equal(row["obs"]["proprio"][0], samples.qpos[start])
                or not np.array_equal(row["next_obs"]["proprio"][0], samples.qpos[stop])
            ):
                raise ValueError("ARX cached human replay no longer matches its measured window")
            spans.remove((start, stop))
