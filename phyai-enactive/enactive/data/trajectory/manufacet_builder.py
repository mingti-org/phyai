"""Build exhaustive training over ManuFacet release videos and physical commands."""

from __future__ import annotations

from enactive.core.common.action_representation import ABSOLUTE_TARGET
from enactive.core.config.visual_memory import normalize_visual_memory_config
from enactive.data.common.frame_sampling import build_frame_sampler
from enactive.data.common.lerobot_metadata import feature_axis_labels, feature_image_size
from enactive.data.common.mixtures import DeterministicFractionDataset, source_sample_fraction
from enactive.data.common.result import VLADataBuildResult, physical_state_layout
from enactive.data.trajectory.manufacet import ManuFacetDataset


def build_manufacet_trajectory_data(
    *, config, data_args, training_args, action_horizon, world_size, rank, traj_repr, inspect_sample=True, **_
):
    if traj_repr != ABSOLUTE_TARGET or len(config["datasets"]) != 1:
        raise ValueError("ManuFacet requires one release root and recorded absolute end-effector targets")
    memory = normalize_visual_memory_config(getattr(data_args, "visual_memory_config", None))
    if memory.get("history"):
        raise ValueError("ManuFacet supplies three current camera frames per sample")
    entry = config["datasets"][0]
    if not entry.get("norm_stats_path"):
        raise ValueError("ManuFacet requires norm_stats_path from the selected training release(s)")
    if not entry.get("require_all_episodes", True):
        raise ValueError("ManuFacet requires complete episode catalogues for normalization and sampling")
    seed = int(config.get("seed", getattr(training_args, "seed", 42)))
    source = ManuFacetDataset(
        entry["path"],
        norm_stats_path=entry["norm_stats_path"],
        action_horizon=action_horizon,
        seed=seed,
        episode_cache_size=int(entry.get("episode_cache_size", 2)),
        video_file_cache_size=int(entry.get("video_file_cache_size", 3)),
        video_decode_threads=int(entry.get("video_decode_threads", 1)),
        normalization_arithmetic=entry.get("normalization_arithmetic", "float32"),
        supervise_repeated_action_tail=entry.get("supervise_repeated_action_tail", False),
    )
    if inspect_sample:
        source[0]
        source.clear_runtime_caches()
    fraction = source_sample_fraction(entry)
    dataset = source if fraction == 1 else DeterministicFractionDataset(source, sample_fraction=fraction, seed=seed)
    sampler = build_frame_sampler(
        dataset, config=config, training_args=training_args, world_size=world_size, rank=rank,
        block_frames=entry.get("shuffle_block_frames", 1),
    )
    features = source.info["features"]
    video = {}
    for view, key in source.image_views.items():
        video[view] = {
            "source_key": key,
            "resolution": list(feature_image_size(features[key])),
            "channels": 3,
            "fps": source.info["fps"],
        }
    modalities = {"video": video}
    for modality, name, key in (("state", "state", "observation.state"), ("action", "actions", "action")):
        vector = {
            "source_key": key,
            "shape": features[key]["shape"],
            "dimension_names": list(feature_axis_labels(features[key])),
            "continuous": True,
        }
        modalities[modality] = {name: vector}
    control_mode = "absolute_eef_pose_gripper"
    modalities["action"]["actions"].update(
        absolute=True, representation=ABSOLUTE_TARGET, action_contract="control_command", control_mode=control_mode
    )
    stats = source.norm_stats
    metadata = {
        "statistics": {"state": {"state": stats["state"]}, "action": {"actions": stats["actions"]}},
        "modalities": modalities,
        "embodiment_tag": "control_action",
        "robot_type": source.info["robot_type"],
        "control_mode": control_mode,
        "normalization_arithmetic": source.normalization_arithmetic,
        "supervise_repeated_action_tail": source.supervise_repeated_action_tail,
    }
    return VLADataBuildResult(
        data_kind="trajectory",
        train_dataset=dataset,
        eval_dataset=None,
        train_sampler=sampler,
        sample_contract="control_action_physical_v1",
        norm_stats={"state": stats["state"], "action": stats["actions"]},
        checkpoint_metadata={"control_action": metadata},
        state_layouts=(physical_state_layout(metadata),),
    )
