"""Frozen feature cache for model-owned RLT actor imitation, split by episode."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import Dataset

from enactive.core.common.joint_action import (
    joint_axis_unit,
    joint_position_action_contract_from_metadata,
    resolve_joint_action_coordinates,
    validate_joint_delta_mask,
)
from enactive.runtime.inference.common.precision import InferencePrecision
from enactive.modeling.models.common.rlt_initialization import digest_payload, file_digest
from enactive.training.rl.common.rlt_assets import FEATURE_IDENTITY_VERSION
from enactive.training.rl.common.rlt_journal import atomic_torch_save


def read_feature_manifest(root: Path) -> dict:
    manifest = json.loads((root / "features.json").read_text())
    payload = {key: value for key, value in manifest.items() if key != "digest"}
    if manifest.get("schema") != "enactive_rlt_features_v1" or digest_payload(payload) != manifest.get("digest"):
        raise ValueError("Invalid RLT feature cache manifest")
    return manifest


class RLTFeatureDataset(Dataset):
    def __init__(self, root, episode_ids=None, *, demonstrations: bool = False):
        self.root = Path(root)
        self.demonstrations = demonstrations
        self.manifest = read_feature_manifest(self.root)
        if self.manifest["feature"].get("version") != FEATURE_IDENTITY_VERSION:
            source = "--runtime RUNTIME" if demonstrations else "--config JOB"
            raise ValueError(f"RLT feature execution identity changed; rerun enactive train prepare {source}")
        if demonstrations and not self.manifest["source"].get("demonstration_annotations_sha256"):
            raise ValueError("Offline Actor–Critic fitting needs a reviewed demonstration cache from enactive train prepare --runtime RUNTIME")
        entries = self.manifest["samples"]
        available = {e["episode_id"] for e in entries}
        selected = set(available if episode_ids is None else episode_ids)
        if not selected or not selected <= available:
            raise ValueError("Feature episode selection is empty or unknown")
        self.entries = [e for e in entries if e["episode_id"] in selected]
        self.episode_ids = sorted(selected)
        for entry in self.entries:
            filename = entry["file"]
            if Path(filename).name != filename or file_digest(self.root / filename) != entry["sha256"]:
                raise ValueError("Feature sample identity differs")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        row = torch.load(self.root / self.entries[index]["file"], map_location="cpu", weights_only=True)
        cfg = self.manifest["actor_config"]
        obs = row["obs"]
        shapes = {
            "z_rl": (cfg["z_dim"],),
            "proprio": (cfg["proprio_dim"],),
            "ref_chunk": (self.manifest["reference_horizon"], cfg["action_dim"]),
        }
        for key, shape in shapes.items():
            if tuple(obs[key].shape) != shape or not torch.isfinite(obs[key]).all():
                raise ValueError(f"Invalid cached {key}")
        mask = row["valid_mask"]
        if mask.shape != (cfg["chunk_size"],) or mask.dtype != torch.bool or not mask.any():
            raise ValueError("Invalid cached action mask")
        if not torch.equal(mask, torch.arange(len(mask)) < mask.sum()):
            raise ValueError("Cached valid steps must form a contiguous prefix")
        result = {"obs": {k: v.float() for k, v in obs.items()}, "valid_mask": mask}
        if self.demonstrations:
            target = row.get("demonstration", {})
            actions, rewards = target.get("actions"), target.get("rewards")
            if (
                not isinstance(actions, torch.Tensor)
                or not isinstance(rewards, torch.Tensor)
                or actions.shape != (cfg["chunk_size"], cfg["action_dim"])
                or rewards.shape != mask.shape
                or not actions.is_floating_point()
                or not rewards.is_floating_point()
                or not torch.isfinite(actions).all()
                or not torch.isfinite(rewards).all()
                or actions[~mask].ne(0).any()
                or rewards[~mask].ne(0).any()
                or type(target.get("terminal")) is not bool
            ):
                raise ValueError("Invalid cached RLT demonstration actions, rewards or terminal flag")
            result["demonstration"] = {
                "actions": actions.float(), "rewards": rewards.float(), "terminal": target["terminal"]
            }
        return result


def collate_features(rows):
    return {
        "obs": {k: torch.stack([r["obs"][k] for r in rows]) for k in rows[0]["obs"]},
        "valid_mask": torch.stack([r["valid_mask"] for r in rows]),
    }


def rehearsal_dataset(root: str, initialization: dict) -> tuple[RLTFeatureDataset, dict]:
    """Select exactly the admitted training distribution, never its holdout."""
    data = RLTFeatureDataset(root, initialization["training_episodes"])
    identity = feature_selection_identity(data)
    if (
        identity != initialization.get("training_data_identity")
        or data.manifest["digest"] != initialization.get("feature_cache_digest")
        or data.manifest["feature"] != initialization["feature"]
        or data.manifest["actor_config"]
        != {k: v for k, v in initialization["actor_config"].items() if k != "input_normalization"}
    ):
        raise ValueError("BC rehearsal cache differs from admitted actor training identity")
    holdout = RLTFeatureDataset(root, initialization["validation_episodes"])
    require_disjoint_features(identity, feature_selection_identity(holdout))
    return data, {
        "version": 1,
        "initialization": initialization["digest"],
        "training": identity,
        "feature": data.manifest["feature"],
        "actor_config": data.manifest["actor_config"],
        "sampling": "uniform_with_replacement_online_microbatch_size",
        "objective": "stochastic_reference_bc_mixture",
    }


def write_feature_cache(rows, root, *, actor_config, feature, reference_horizon, source):
    root = Path(root)
    staging = root.with_name(root.name + ".incomplete")
    if root.exists():
        raise ValueError("Feature cache output already exists")
    staging.mkdir(parents=True, exist_ok=False)
    samples = []
    for index, row in enumerate(rows):
        name = f"sample-{index:08d}.pt"
        payload = {key: row[key] for key in ("obs", "valid_mask", "demonstration") if key in row}
        atomic_torch_save(payload, staging / name)
        samples.append(
            {
                "file": name,
                "sha256": file_digest(staging / name),
                "episode_id": str(row["episode_id"]),
                "frame_index": int(row["frame_index"]),
            }
        )
    if not samples:
        raise ValueError("Offline trajectory selection has no samples")
    manifest = {
        "schema": "enactive_rlt_features_v1",
        "actor_config": actor_config,
        "feature": feature,
        "reference_horizon": reference_horizon,
        "source": source,
        "samples": samples,
    }
    manifest["digest"] = digest_payload(manifest)
    (staging / "features.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    dataset = RLTFeatureDataset(staging, demonstrations=bool(source.get("demonstration_annotations_sha256")))
    for index in range(len(dataset)):
        dataset[index]
    os.rename(staging, root)
    return {"output": str(root), "samples": len(samples), "episode_ids": dataset.episode_ids}


def _load_stage2_intervals(payload: dict) -> dict[int, dict[int, tuple[int, int, str]]]:
    if not isinstance(payload, dict) or set(payload) != {"episodes"} or not isinstance(payload["episodes"], list):
        raise ValueError("Stage 2 annotations require an episodes list")
    intervals: dict[int, dict[int, tuple[int, int, str]]] = {}
    for row in payload["episodes"]:
        fields = ("source_index", "episode_index", "start_frame", "end_frame", "outcome")
        if not isinstance(row, dict) or set(row) != set(fields):
            raise ValueError("Stage 2 annotations require source_index, episode_index, start_frame, end_frame and outcome")
        source, episode, start, end, outcome = (row[key] for key in fields)
        if (
            any(type(value) is not int or value < 0 for value in (source, episode, start, end))
            or end < start
            or outcome not in ("success", "failure")
        ):
            raise ValueError("Stage 2 annotations require inclusive nonnegative frame intervals and a known outcome")
        entries = intervals.setdefault(source, {})
        if episode in entries:
            raise ValueError("Stage 2 annotations must select each episode once")
        entries[episode] = (start, end, outcome)
    if not intervals:
        raise ValueError("Stage 2 annotations must select at least one episode")
    return intervals


@dataclass(frozen=True)
class OfflineReplayAdmission:
    manifest: dict
    checkpoint_metadata: dict
    representation: str
    readers: dict[int, type]
    source_paths: list[str]
    intervals: dict[int, dict[int, tuple[int, int, str]]] | None
    annotations_sha256: str | None


def _vector(block: dict, modality: str, width: int) -> dict:
    modalities = block.get("modalities")
    vectors = modalities.get(modality) if isinstance(modalities, dict) else None
    if not isinstance(vectors, dict) or len(vectors) != 1:
        raise ValueError(f"Replay requires an explicit physical {modality} vector")
    vector = next(iter(vectors.values()))
    if (
        not isinstance(vector, dict) or vector.get("shape") != [width] or type(vector["shape"][0]) is not int
        or vector.get("continuous", True) is not True
    ):
        raise ValueError(f"Replay requires a continuous {modality} vector of width {width}")
    return vector


def _joint_axes(vector: dict, modality: str) -> tuple[str, ...]:
    names = vector.get("dimension_names")
    if (
        not isinstance(names, list) or len(names) != vector["shape"][0]
        or any(not isinstance(name, str) or not name.strip() or (name.startswith("d") and name[1:].isdigit())
               for name in names) or len(set(names)) != len(names)
    ):
        raise ValueError(f"Replay requires explicit, unique joint-position {modality} axis names")
    return tuple(names)


def _joint_replay_coordinates(data_coordinates, checkpoint, source_contract, checkpoint_contract, summary, mismatch):
    from enactive.training.rl.common.rlt_feature_contract import action_encoding_from_coordinates

    coordinates = [resolve_joint_action_coordinates(value, contract) for value, contract in (
        (data_coordinates, source_contract), (checkpoint.get("action_coordinates"), checkpoint_contract),
        (summary.get("joint_action_coordinates"), checkpoint_contract),
    ) if value is not None]
    encoding = summary["action_encoding"]
    if coordinates:
        if any(value != coordinates[0] for value in coordinates[1:]):
            raise ValueError(mismatch.format("joint_action_coordinates"))
        expected = action_encoding_from_coordinates(coordinates[0])
        for field in ("version", "scale", "center", "delta_mask", "source_to_robot_scale", "source_to_robot_offset"):
            if encoding.get(field) != expected.get(field):
                raise ValueError(mismatch.format(f"joint_action_coordinates {field}"))
        return coordinates[0]
    if source_contract.reference_frame == "master":
        from enactive.modeling.models.common.rlt_action import RLTActionEncoding

        if summary.get("source_to_robot_calibrated") is not True or not {
            "source_to_robot_scale", "source_to_robot_offset",
        } <= encoding.keys():
            raise ValueError("Master-frame replay requires an explicit source-to-robot calibration")
        RLTActionEncoding(source_contract.action_dim, encoding)
    else:
        for field, identity in (("source_to_robot_scale", 1.), ("source_to_robot_offset", 0.)):
            if field in encoding and encoding[field] != [identity] * source_contract.action_dim:
                raise ValueError("Robot-frame replay cannot apply another source-to-robot calibration")
    return {}


def _validate_replay_units(vectors, summary, coordinates, normalized_grippers, mismatch):
    width = summary["action_dim"]
    unit_vectors = []
    for declaration, field in ((summary, "action_units"), (coordinates, "axis_units"),
                               *((vector, "units") for vector in vectors)):
        if field not in declaration:
            continue
        units = declaration[field]
        if field == "action_units" and units is None:
            continue
        if field == "units" and isinstance(units, str):
            units = [units] * width
        if (not isinstance(units, list) or len(units) != width
                or not all(isinstance(unit, str) and unit.strip() for unit in units)):
            raise ValueError(f"Replay {field} must specify units for each of the {width} axes")
        unit_vectors.append(units)
    gripper_units = [block["gripper_unit"] for block in (*vectors, summary["action_encoding"], coordinates)
                     if "gripper_unit" in block]
    if any(not isinstance(unit, str) or not unit.strip() for unit in gripper_units) or len(set(gripper_units)) > 1:
        raise ValueError(mismatch.format("gripper unit"))
    names = [vector["dimension_names"] for vector in vectors if "dimension_names" in vector]
    for position in range(width):
        units = {vector[position] for vector in unit_vectors}
        labels = [axes[position] for axes in names]
        units.update(unit for name in labels if (unit := joint_axis_unit(name)) is not None)
        if position in normalized_grippers:
            units.add("normalized")
        if position in normalized_grippers or any("gripper" in name.lower() for name in labels):
            units.update(gripper_units)
        if len(units) > 1:
            raise ValueError(mismatch.format(f"axis {position} units or gripper convention"))


def _validate_command_replay(source, checkpoint, states, actions, encoding, representation, checkpoint_representation, mismatch):
    if encoding["version"] != "direct_affine_v1" or representation != "step_delta" or representation != checkpoint_representation:
        raise ValueError(mismatch.format("controller command representation"))
    if source.get("control_mode") != checkpoint.get("control_mode"):
        raise ValueError(mismatch.format("control_mode"))
    for field in ("absolute", "representation", "delta_mask"):
        if states[0].get(field) != states[1].get(field):
            raise ValueError(mismatch.format(f"state {field}"))
    for left, right in (states, actions):
        for field in ("dimension_names", "units", "gripper_unit", "gripper_convention", "reference_frame", "source_key",
                      "control_mode", "action_contract"):
            if left.get(field) != right.get(field):
                raise ValueError(mismatch.format(field))
    for action in actions:
        if (action.get("representation", representation) != representation or action.get("absolute", False) is not False
                or "delta_mask" in action):
            raise ValueError(mismatch.format("native action representation"))


def _validate_replay_source(
    index: int, reader: type, metadata: dict, checkpoint_metadata: dict, summary: dict, representation: str,
    checkpoint_representation: str, *, normalized_grippers: tuple[int, ...], data_coordinates: dict | None,
) -> None:
    key = reader.metadata_key
    if not isinstance(metadata, dict) or not all(isinstance(block.get(key), dict) for block in (metadata, checkpoint_metadata)):
        raise ValueError(f"Replay source {index} requires matching {reader.sample_contract} checkpoint metadata")
    source, checkpoint = metadata[key], checkpoint_metadata[key]
    mismatch = f"Replay source {index} {{}} differs from the checkpoint"
    if source.get("robot_type") != checkpoint.get("robot_type"):
        raise ValueError(mismatch.format("robot_type"))
    width = summary["action_dim"]
    encoding = summary["action_encoding"]
    joint = key == "joint_position"
    actions = tuple(_vector(block, "action", width) for block in (source, checkpoint))
    states = tuple(_vector(block, "state", summary["proprio_dim"]) for block in (source, checkpoint))
    for modality in ("action", "state"):
        if source["modalities"][modality].keys() != checkpoint["modalities"][modality].keys():
            raise ValueError(mismatch.format(f"{modality} vector identity"))
    if not joint:
        _validate_command_replay(source, checkpoint, states, actions, encoding, representation, checkpoint_representation, mismatch)
        _validate_replay_units(actions, summary, {}, normalized_grippers, mismatch)
        return

    if not isinstance(source.get("robot_type"), str) or source["robot_type"].strip().lower() in {"", "unknown"}:
        raise ValueError("Joint-position replay requires an explicit robot_type")
    for modality, (left, right) in (("action", actions), ("state", states)):
        if _joint_axes(left, modality) != _joint_axes(right, modality):
            raise ValueError(mismatch.format(f"{modality} axes"))
        if left.get("gripper_convention") != right.get("gripper_convention"):
            raise ValueError(mismatch.format(f"{modality} gripper convention"))
    if summary["proprio_dim"] != width or any(
        state.get("absolute") is not True or state.get("reference_frame", "robot") != "robot"
        or state.get("representation", "absolute_target") != "absolute_target"
        or ("delta_mask" in state and any(validate_joint_delta_mask(state["delta_mask"], action_dim=width)))
        for state in states
    ):
        raise ValueError(mismatch.format("absolute robot proprioception"))
    source_contract = joint_position_action_contract_from_metadata(metadata)
    checkpoint_contract = joint_position_action_contract_from_metadata(checkpoint_metadata)
    if (source_contract is None or checkpoint_contract is None or source_contract.representation != representation
            or checkpoint_contract.representation != checkpoint_representation
            or source_contract.reference_frame != checkpoint_contract.reference_frame):
        raise ValueError(mismatch.format("joint-position action representation or reference_frame"))
    masks = set()
    for vector, contract in zip(actions, (source_contract, checkpoint_contract), strict=True):
        if "absolute" not in vector and "representation" not in vector:
            raise ValueError("Replay requires explicit joint-position action semantics")
        if not contract.is_absolute_target:
            if vector.get("anchor", "observation.state") != "observation.state":
                raise ValueError(mismatch.format("proprioception anchor"))
            masks.add(contract.delta_mask)
    if encoding["version"] == "chunk_anchor_v1":
        masks.add(validate_joint_delta_mask(encoding.get("delta_mask"), action_dim=width))
    if len(masks) > 1:
        raise ValueError(mismatch.format("joint-position delta_mask"))

    coordinates = _joint_replay_coordinates(data_coordinates, checkpoint, source_contract, checkpoint_contract, summary, mismatch)
    _validate_replay_units((*states, *actions), summary, coordinates, normalized_grippers, mismatch)


def _require_replay_reader(reader, index: int, *, reviewed: bool) -> None:
    methods = ("iter_episode_indices", "clear_runtime_caches")
    if reviewed:
        methods += ("iter_reviewed_episode_indices", "reviewed_absolute_actions")
    if not all(callable(getattr(reader, method, None)) for method in methods):
        raise ValueError(f"Replay source {index} lacks the required {'reviewed interval' if reviewed else 'ordered replay'} reader")


def admit_offline_replay(
    root: Path, summary: dict, raw_data: dict, *, demonstration_annotations: str | Path | None = None,
) -> OfflineReplayAdmission:
    """Admit selected source headers against Stage 1 without building datasets, hashing weights or decoding rows."""
    from enactive.core.checkpoint.metadata import load_checkpoint_vla_metadata
    from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
    from enactive.data.adapters import get_adapter_implementation, get_dataset_adapter
    from enactive.data.vla import normalize_dataset_config, resolve_trajectory_representation_from_config

    normalized, _ = normalize_dataset_config(raw_data)
    if normalized["action_horizon"] != summary["num_action_chunks"]:
        raise ValueError("Offline trajectory and frozen reference horizons differ")
    if summary["action_encoding"]["version"] not in ("chunk_anchor_v1", "direct_affine_v1"):
        raise ValueError("Unsupported replay action encoding")
    encoding = summary["action_encoding"]
    if encoding["version"] == "chunk_anchor_v1":
        if not any(validate_joint_delta_mask(encoding.get("delta_mask"), action_dim=summary["action_dim"])):
            raise ValueError("Chunk-anchor replay requires a nonempty delta_mask")
    elif "delta_mask" in encoding:
        raise ValueError("Direct affine replay does not accept a delta_mask")
    manifest = validate_loadable_policy_checkpoint(root)
    runtime = manifest.get("runtime") or {}
    if runtime.get("valid_action_dim") != summary["action_dim"] or runtime.get("action_horizon") != normalized["action_horizon"]:
        raise ValueError("Replay dimensions differ from the Stage 1 checkpoint manifest")
    if not runtime.get("trajectory_representation"):
        raise ValueError("Replay requires the Stage 1 trajectory_representation")
    checkpoint_metadata = load_checkpoint_vla_metadata(root, manifest) or {}
    if sum(isinstance(block, dict) and isinstance(block.get("modalities"), dict) and "action" in block["modalities"]
           for block in checkpoint_metadata.values()) > 1:
        raise ValueError("Checkpoint has ambiguous physical action metadata")
    intervals = digest = None
    entries = normalized["datasets"]
    if demonstration_annotations is not None:
        content = Path(demonstration_annotations).read_bytes()
        intervals = _load_stage2_intervals(json.loads(content))
        digest = hashlib.sha256(content).hexdigest()
        if not intervals.keys() <= set(range(len(entries))):
            raise ValueError("Annotated Stage 2 source is missing from the dataset")
    selected = range(len(entries)) if intervals is None else sorted(intervals)
    representation = resolve_trajectory_representation_from_config(
        {**normalized, "datasets": [entries[index] for index in selected]}
    )
    readers = {}
    for index in selected:
        entry = entries[index]
        adapter = get_dataset_adapter(entry["adapter"])
        builder = adapter.implementation
        if builder is None and adapter.implementation_loader is not None:
            builder = get_adapter_implementation(adapter.name, builder=adapter.builder)
        reader = getattr(builder, "replay_reader", None)
        _require_replay_reader(reader, index, reviewed=intervals is not None)
        if not callable(getattr(reader, "inspect_replay_metadata", None)):
            raise ValueError(f"Replay source {index} adapter {adapter.name!r} cannot inspect the physical source contract")
        if adapter.action_dim != summary["action_dim"]:
            raise ValueError(f"Replay source {index} adapter action width differs from the checkpoint")
        metadata = reader.inspect_replay_metadata(entry, representation)
        _validate_replay_source(index, reader, metadata, checkpoint_metadata, summary, representation,
                                runtime["trajectory_representation"], normalized_grippers=adapter.normalized_gripper_indices,
                                data_coordinates=normalized.get("joint_action_coordinates"))
        readers[index] = reader
    return OfflineReplayAdmission(manifest, checkpoint_metadata, representation, readers,
                                  [str(Path(entry["path"]).expanduser().resolve()) for entry in entries], intervals, digest)


def prepare_features(
    rl_config_path, data_config, output, *, device="cpu", stride=25, seed=1234,
    demonstration_annotations: str | Path | None = None, dry_run: bool = False, repo: Path | None = None,
):
    """Reuse canonical trajectory builder and frozen feature hook; no robot I/O."""
    from enactive.training.rl.common.rlt_feature_contract import episode_feature_contract
    from enactive.training.rl.config import load_rl_config

    config = load_rl_config(rl_config_path, repo=repo)
    summary = episode_feature_contract(config)
    algorithm = dict(config["algorithm"])
    if "head_component" in summary:
        algorithm["critic_input_projection"] = summary["head_component"]["critic_input_projection"]
    return prepare_features_from_contract(
        Path(config["model"]["model_path"]).expanduser(), summary, algorithm, data_config, output,
        device=device, stride=stride, seed=seed, demonstration_annotations=demonstration_annotations, dry_run=dry_run,
    )


def prepare_features_from_contract(
    root: Path, summary: dict, algorithm: dict, data_config, output, *, device="cpu", stride=25, seed=1234,
    demonstration_annotations: str | Path | None = None, raw_data: dict | None = None, dry_run: bool = False,
):
    from enactive.data.adapters import get_dataset_adapter
    from enactive.data.vla import read_dataset_config, build_vla_data
    from enactive.modeling.models.common.registry import load_enactive_model
    from enactive.training.rl.common.rlt_assets import feature_execution_identity
    from enactive.data.common.mixtures import DeterministicFractionDataset

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Frozen feature extraction is a single-process command")
    if type(stride) is not int or stride < 1:
        raise ValueError("Feature extraction stride must be positive")
    if raw_data is None:
        raw_data = read_dataset_config(data_config)
    admission = admit_offline_replay(root, summary, raw_data, demonstration_annotations=demonstration_annotations)
    annotations = admission.intervals
    demonstration_source = {}
    if annotations is not None:
        demonstration_source["demonstration_annotations_sha256"] = admission.annotations_sha256
        if "critic_input_projection" in algorithm:
            demonstration_source["critic_input_projection"] = algorithm["critic_input_projection"]
        stride = summary["chunk_size"]
    if "joint_action_coordinates" in summary:
        demonstration_source["joint_action_coordinates"] = summary["joint_action_coordinates"]
    actor_config = {
        "z_dim": summary["z_dim"],
        "proprio_dim": summary["proprio_dim"],
        "action_dim": summary["action_dim"],
        "chunk_size": summary["chunk_size"],
        "action_std": summary["action_std"] if "action_std" in summary else algorithm["action_std"],
        "action_encoding": summary["action_encoding"],
    }
    if "head_component" in summary:
        actor_config = deepcopy(summary["head_component"]["actor_config"])
    if dry_run:
        return {"checkpoint": str(root), "data": str(data_config), "features": str(output), "stride": stride,
                "action_encoding": actor_config["action_encoding"], "device": str(device), "seed": seed}
    manifest = admission.manifest
    feature = feature_execution_identity(root, summary)
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[summary["parameter_precision"]]
    model = load_enactive_model(str(root), torch_dtype=dtype).eval().to(device)
    model.requires_grad_(False)
    precision = InferencePrecision(summary["compute_precision"])
    model_device = next(model.parameters()).device
    precision.validate_device(model_device)
    precision.validate_model(model)
    model.configure_policy_input_runtime(
        checkpoint=root, manifest=manifest, num_inference_steps=summary["num_inference_steps"]
    )
    versions = {k: v._version for k, v in model.named_parameters()}
    memory = deepcopy(model.config.visual_memory)

    def source_datasets():
        for source_index, reader in admission.readers.items():
            entry = raw_data["datasets"][source_index]
            intervals = None if annotations is None else annotations.get(source_index)
            data = build_vla_data(
                config_path=data_config,
                config_data={**raw_data, "datasets": [entry]},
                data_args=SimpleNamespace(visual_memory_config=memory),
                training_args=SimpleNamespace(seed=seed),
                traj_repr=admission.representation,
                resolved_inject_rel_pose_generator=False,
                world_size=1,
                rank=0,
                is_main_process=True,
                inspect_sample=False,
            )
            if data.sample_contract != reader.sample_contract:
                raise ValueError(
                    f"Offline replay source {source_index} features require {reader.sample_contract} samples"
                )
            _validate_replay_source(
                source_index, reader, data.checkpoint_metadata, admission.checkpoint_metadata, summary,
                admission.representation, manifest["runtime"]["trajectory_representation"],
                normalized_grippers=get_dataset_adapter(entry["adapter"]).normalized_gripper_indices,
                data_coordinates=data.checkpoint_metadata[reader.metadata_key].get("action_coordinates"),
            )
            dataset = data.train_dataset
            ordered = dataset.dataset if isinstance(dataset, DeterministicFractionDataset) else dataset
            _require_replay_reader(ordered, source_index, reviewed=intervals is not None)
            if intervals is not None and getattr(ordered, "action_contract", None) != joint_position_action_contract_from_metadata(
                data.checkpoint_metadata
            ):
                raise ValueError(f"Replay source {source_index} differs from the admitted reviewed joint action contract")
            yield source_index, intervals, dataset

    sources = source_datasets()
    if annotations is not None:
        sources = tuple(sources)

    def rows():
        expected = set() if annotations is None else {
            (source, episode, frame)
            for source, episodes in annotations.items()
            for episode, (start, end, _) in episodes.items()
            for frame in range(start, end + 1, stride)
        }
        for source_index, intervals, dataset in sources:
            subset = dataset if isinstance(dataset, DeterministicFractionDataset) else None
            ordered = subset.dataset if subset is not None else dataset
            previous_episode, policy_state = None, None
            try:
                # The shared reader inverts its training permutation and retains
                # configured subsets while iterating source/episode/frame order.
                indices = ordered.iter_episode_indices(step=stride) if intervals is None else ordered.iter_reviewed_episode_indices(
                    step=stride, frame_intervals={key: (start, end) for key, (start, end, _) in intervals.items()}
                )
                for index in indices:
                    if subset is not None:
                        index = subset.index_for_source(index)
                        if index is None:
                            continue
                    sample = dataset[index]
                    meta = sample["sample_meta"]
                    episode_id = f"source{source_index:03d}-episode{int(meta['episode_index']):06d}"
                    if episode_id != previous_episode:
                        policy_state = (
                            model.initial_policy_state(1, device=device)
                            if model.stream_capabilities.supports_stateful_policy
                            else None
                        )
                        previous_episode = episode_id
                    torch.manual_seed(seed + index)
                    history = {
                        key: sample[key]
                        for key in ("visual_memory_frames", "visual_memory_frame_gaps")
                        if key in sample
                    }
                    with torch.no_grad(), precision.autocast(model_device):
                        obs = model.extract_rl_observation(
                            instruction=sample["instruction"],
                            rgb_views=sample["rgb_views"],
                            proprio_state=sample["state"],
                            policy_state=policy_state,
                            **history,
                        )
                    policy_state = obs.pop("policy_state", policy_state)
                    pad = torch.as_tensor(meta["action_is_pad"])
                    if pad.dtype != torch.bool or pad.shape != (summary["num_action_chunks"],):
                        raise ValueError("Replay sample requires a boolean padding mask over the full action horizon")
                    pad = pad[: summary["chunk_size"]]
                    row = {
                        "episode_id": episode_id,
                        "frame_index": meta["frame_index"],
                        "obs": {k: v[0].detach().float().cpu() for k, v in obs.items()},
                        "valid_mask": ~pad,
                    }
                    if intervals is not None:
                        episode = int(meta["episode_index"])
                        frame = int(meta["frame_index"])
                        identity = (source_index, episode, frame)
                        if identity not in expected:
                            raise ValueError(f"Unexpected or repeated Stage 2 anchor {identity}")
                        expected.remove(identity)
                        _, end, outcome = intervals[episode]
                        steps = min(stride, end - frame + 1)
                        if pad[:steps].any():
                            raise ValueError("Annotated Stage 2 interval includes padded demonstration actions")
                        valid = torch.arange(stride) < steps
                        terminal = frame + steps - 1 == end
                        actions = torch.zeros(stride, summary["action_dim"])
                        physical = ordered.reviewed_absolute_actions(sample)
                        if physical.shape != (summary["num_action_chunks"], summary["action_dim"]):
                            raise ValueError("Reviewed action chunk differs from the physical action contract")
                        actions[:steps] = torch.as_tensor(physical[:steps])
                        rewards = torch.zeros(stride)
                        if terminal and outcome == "success":
                            rewards[steps - 1] = 1
                        row["valid_mask"] = valid
                        row["demonstration"] = {"actions": actions, "rewards": rewards, "terminal": terminal}
                    yield row
            finally:
                ordered.clear_runtime_caches()
        if expected:
            raise ValueError(f"Annotated Stage 2 chunks are missing from the dataset: {sorted(expected)[:5]}")
        if any(v._version != versions[k] for k, v in model.named_parameters()):
            raise RuntimeError("Frozen Stage1 parameters changed during feature extraction")

    return write_feature_cache(
        rows(),
        output,
        actor_config=actor_config,
        feature=feature,
        reference_horizon=summary["num_action_chunks"],
        source={
            "data_config_sha256": file_digest(data_config),
            "stride": stride,
            "seed": seed,
            **demonstration_source,
            "datasets": [
                {"prefix": f"source{i:03d}-", "path": path} for i, path in enumerate(admission.source_paths)
            ],
        },
    )


def feature_selection_identity(data):
    source = data.manifest.get("source", {})
    return {
        "cache": data.manifest["digest"],
        "source": source.get("data_config_sha256"),
        "datasets": source.get("datasets", []),
        "episodes": list(data.episode_ids),
        "samples": sorted({entry["sha256"] for entry in data.entries}),
    }


def require_disjoint_features(training, holdout):
    """Reject copied caches, changed sampling of the same episodes, and duplicates."""
    shared_episodes = set(training["episodes"]) & set(holdout["episodes"])
    same_source = training["cache"] == holdout["cache"] or (
        training.get("source") and training["source"] == holdout.get("source")
    )
    # Newly prepared caches also retain source dataset identity, independent of
    # stride, RNG seed and YAML formatting. Episode indices are source-local.
    for a in training.get("datasets", []):
        for b in holdout.get("datasets", []):
            if a["path"] == b["path"]:
                left = {ep.removeprefix(a["prefix"]) for ep in training["episodes"] if ep.startswith(a["prefix"])}
                right = {ep.removeprefix(b["prefix"]) for ep in holdout["episodes"] if ep.startswith(b["prefix"])}
                if left & right:
                    raise ValueError("Training observations overlap independent admission episodes")
    if (same_source and shared_episodes) or set(training.get("samples", [])) & set(holdout.get("samples", [])):
        raise ValueError("Training observations overlap independent admission episodes")
