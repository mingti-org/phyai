# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Single-source and finite-mixture LeRobot map datasets."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Sequence, Union
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, ValidationError
from torch.utils.data import Dataset
from tqdm import tqdm

from .video import get_frames_by_timestamps, worker_video_readers

from .embodiment_tags import EmbodimentTag
from .schema import (
    DatasetMetadata,
    DatasetStatisticalValues,
    LeRobotModalityMetadata,
    LeRobotStateActionMetadata,
    StateActionMetadata,
)
from enactive.data.common.episode_steps import EpisodeSteps
from enactive.core.common.rank_logging import rank0_print
from enactive.core.common.training_rng import TRAINING_RNG_KEY_FIELD, make_training_rng_key
from enactive.data.common.mixtures import (
    affine_permutation,
    effective_sample_count,
    normalize_sampling_mode,
    source_sample_fraction,
)

if TYPE_CHECKING:
    from .transform.base import ComposedModalityTransform

LE_ROBOT_MODALITY_FILENAME = "meta/modality.json"
LE_ROBOT_EPISODE_FILENAME = "meta/episodes.jsonl"
LE_ROBOT_TASKS_FILENAME = "meta/tasks.jsonl"
LE_ROBOT_INFO_FILENAME = "meta/info.json"
LE_ROBOT_STATS_FILENAME = "meta/stats.json"
LE_ROBOT_DATA_FILENAME = "data/*/*.parquet"
LE_ROBOT_EPISODE_EXTRAS_FILENAME = "meta/episodes_extras.jsonl"


def _normalized_task_progress(
    frame_index: np.ndarray,
    max_length: int,
) -> np.ndarray:
    if max_length <= 0:
        raise ValueError(f"trajectory length must be positive, got {max_length}")
    indices = np.asarray(frame_index, dtype=np.float32)
    if max_length == 1:
        return np.ones_like(indices, dtype=np.float32)
    return np.clip(indices / float(max_length - 1), 0.0, 1.0)


def _require_absolute_pose_stats(
    stats: dict | None,
    dataset_path: Path,
) -> dict:
    if stats is None:
        raise RuntimeError(
            "action.abs_pose requires absolute trajectory statistics, but "
            f"traj_stats.json could not be loaded or generated for {dataset_path}. "
            "Run `enactive data warmup-trajectory-stats` for this data config; "
            "delta_pose statistics are not a valid substitute."
        )
    return stats


def calculate_dataset_statistics(parquet_paths: list[Path]) -> dict:
    """Calculate the dataset statistics of all columns for a list of parquet files."""
    # Dataset statistics
    all_low_dim_data_list = []
    # Collect all the data
    for parquet_path in tqdm(
        sorted(list(parquet_paths)),
        desc="Collecting all parquet files...",
    ):
        # Load the parquet file
        parquet_data = pd.read_parquet(parquet_path)
        parquet_data = parquet_data
        all_low_dim_data_list.append(parquet_data)
    all_low_dim_data = pd.concat(all_low_dim_data_list, axis=0)
    # Compute dataset statistics
    dataset_statistics = {}
    for le_modality in all_low_dim_data.columns:
        # print(f"Computing statistics for {le_modality}...")
        # check if the data is the modality is actually a list of numbers
        # skip if it is a string
        if isinstance(all_low_dim_data[le_modality].iloc[0], str):
            rank0_print(f"Skipping {le_modality} because it is a string")
            continue

        np_data = np.vstack(
            [np.asarray(x, dtype=np.float32) for x in all_low_dim_data[le_modality]]
        )
        dataset_statistics[le_modality] = {
            "mean": np.mean(np_data, axis=0).tolist(),
            "std": np.std(np_data, axis=0).tolist(),
            "min": np.min(np_data, axis=0).tolist(),
            "max": np.max(np_data, axis=0).tolist(),
            "q01": np.quantile(np_data, 0.01, axis=0).tolist(),
            "q99": np.quantile(np_data, 0.99, axis=0).tolist(),
        }
    return dataset_statistics


class Delta(ABC):
    def __init__(self):
        self.dataset = None
        self.trajectory_id = None

    def set_dataset_and_traj(self, dataset, trajectory_id):
        self.dataset = dataset
        self.trajectory_id = trajectory_id

    def get_video(self, key: str, step_indices: np.ndarray) -> np.ndarray:
        return self.dataset._fetch_video(self.trajectory_id, key, step_indices)

    def get_state_or_action(self, modality: str, key: str, step_indices: np.ndarray, max_length: int) -> np.ndarray:
        return self.dataset._fetch_state_or_action(self.trajectory_id, modality, key, step_indices, max_length)

    def get_language(self, key: str, step_indices: np.ndarray, max_length: int) -> list[str]:
        return self.dataset._fetch_language(self.trajectory_id, key, step_indices, max_length)

    @abstractmethod
    def get_indices(self, modality: str, key: str, base_index: int, max_length: int) -> np.ndarray:
        """
        Returns the absolute indices for the given key and base_index.
        Args:
            modality (str): The modality name (e.g., "video", "state", "action", "language").
            key (str): The specific key within the modality.
            base_index (int): The base index in the trajectory.
            max_length (int): The maximum length of the trajectory.
        """
        pass
    
    @abstractmethod
    def get_max_delta(self) -> int:
        """
        Returns the maximum delta index this Delta object might access relative to base_index.
        Used for calculating buffer sizes or padding requirements.
        """
        pass


class ConstDelta(Delta):
    def __init__(self, delta_indices: list[int]):
        super().__init__()
        self.delta_indices = np.array(delta_indices)

    def get_indices(self, modality: str, key: str, base_index: int, max_length: int) -> np.ndarray:
        return self.delta_indices + base_index

    def get_max_delta(self) -> int:
        return int(self.delta_indices.max()) if len(self.delta_indices) > 0 else 0


class ModalityConfig(BaseModel):
    """Configuration for a modality."""

    delta_indices: Union[list[int], Delta]
    """Delta indices to sample relative to the current index. The returned data will correspond to the original data at a sampled base index + delta indices."""
    modality_keys: list[str]
    """The keys to load for the modality in the dataset."""
    optional_keys: list[str] = []
    """Keys that may not exist in some datasets. If loading fails, they default to [""]."""

    model_config = ConfigDict(arbitrary_types_allowed=True)


class LeRobotSingleDataset(Dataset):
    """
    Base dataset class for LeRobot that supports sharding.
    """

    def __init__(
        self,
        dataset_path: Path | str,
        modality_configs: dict[str, ModalityConfig],
        embodiment_tag: str | EmbodimentTag,
        video_backend: str = "decord",
        video_backend_kwargs: dict | None = None,
        transforms: ComposedModalityTransform | None = None,
        emit_discrete_action_target: bool = False,
        seed: int = 42,
    ):
        """
        Initialize the dataset.

        Args:
            dataset_path (Path | str): The path to the dataset.
            modality_configs (dict[str, ModalityConfig]): The configuration for each modality. The keys are the modality names, and the values are the modality configurations.
                See `ModalityConfig` for more details.
            video_backend (str): Backend for video reading.
            video_backend_kwargs (dict): Keyword arguments for the video backend when initializing the video reader.
            transforms (ComposedModalityTransform): The transforms to apply to the dataset.
            embodiment_tag (EmbodimentTag): Overload the embodiment tag for the dataset. e.g. define it as "new_embodiment"
        """
        # first check if the path directory exists
        if not Path(dataset_path).exists():
            raise FileNotFoundError(f"Dataset path {dataset_path} does not exist")

        self.modality_configs = modality_configs
        self.video_backend = video_backend
        self.video_backend_kwargs = video_backend_kwargs if video_backend_kwargs is not None else {}
        if transforms is None:
            from .transform.base import ComposedModalityTransform

            transforms = ComposedModalityTransform(transforms=[])
        self.transforms = transforms
        self._emit_discrete_action_target = bool(emit_discrete_action_target)

        self._dataset_path = Path(dataset_path)
        self.seed = int(seed)
        self.epoch = 0
        self._dataset_name = self._dataset_path.name
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        if isinstance(embodiment_tag, EmbodimentTag):
            self.tag = embodiment_tag.value
        else:
            # can be directly a string (name of the embodiment tag)
            self.tag = embodiment_tag

        self._metadata = self._get_metadata(EmbodimentTag(self.tag))
        # _trajectory_ids and _trajectory_lengths are 1D numpy arrays
        # _trajectory_ids is an array of integers, identifying each trajectory
        # _trajectory_lengths is an array of integers, indicating the length of each trajectory (number of steps)
        self._trajectory_ids, self._trajectory_lengths = self._get_trajectories()
        # list[tuple[int,int]]: list of (trajectory_id, base_index) tuples for all steps in the dataset
        # e.g. trajectory_ids: [0, 1, 2], trajectory_lengths: [3, 2, 4]
        # return: [
        #     (0, 0), (0, 1), (0, 2),
        #     (1, 0), (1, 1),
        #     (2, 0), (2, 1), (2, 2), (2, 3)
        # ]
        self._all_steps = EpisodeSteps(zip(self.trajectory_ids, self.trajectory_lengths))
        # dict[str, list[str]]: keys are modality names, values are lists of modality keys
        # this is from the modality configs
        self._modality_keys = self._get_modality_keys()
        # Build set of optional keys from modality configs
        self._optional_modality_keys = self._get_optional_modality_keys()
        # keys are modality.key, values are delta indices
        self._deltas = self._get_deltas()
        self._max_delta_index = self._get_max_delta_index()

        # NOTE(YL): method to predict the task progress
        if "action.task_progress" in self._modality_keys["action"]:
            rank0_print("action.task_progress is in the action modality, task progress will be label")
            self._metadata.modalities.action["task_progress"] = StateActionMetadata(
                absolute=True, rotation_type=None, shape=(1,), continuous=True
            )
            # assume the task progress is uniformly distributed between 0 and 1
            self._metadata.statistics.action["task_progress"] = DatasetStatisticalValues(
                max=[1.0], min=[0.0], mean=[0.5], std=[0.2887], q01=[0.01], q99=[0.99]
            )

        # Auto-inject action.abs_pose metadata if transforms reference it but dataset lacks it.
        # Mirrors the task_progress injection pattern above.
        if "abs_pose" not in self._metadata.modalities.action:
            _needs_abs_pose = any(
                "action.abs_pose" in (getattr(t, "apply_to", None) or [])
                or "action.abs_pose" in (getattr(t, "normalization_modes", None) or {})
                or "action.abs_pose" in (getattr(t, "action_concat_order", None) or [])
                for t in self.transforms.transforms
            )
            if _needs_abs_pose and "delta_pose" in self._metadata.modalities.action:
                # Load statistics from traj_stats.json (per-step abs trajectory distribution)
                from .traj_stats import get_or_compute_traj_stats
                _traj_s = _require_absolute_pose_stats(
                    get_or_compute_traj_stats(self._dataset_path),
                    self._dataset_path,
                )
                # Infer shape from stats: (T, D) for per-step or (D,) for global
                _q99_arr = np.asarray(_traj_s["q99"])
                _abs_shape = tuple(_q99_arr.shape)  # (32, 4) or (4,)
                self._metadata.modalities.action["abs_pose"] = StateActionMetadata(
                    absolute=True, rotation_type=None,
                    shape=_abs_shape, continuous=True,
                )
                self._metadata.statistics.action["abs_pose"] = DatasetStatisticalValues(
                    min=_traj_s["min"], max=_traj_s["max"],
                    q01=_traj_s["q01"], q99=_traj_s["q99"],
                    mean=_traj_s["mean"], std=_traj_s["std"],
                )
                _ps = " (per-step)" if _q99_arr.ndim == 2 else ""
                rank0_print(f"[Dataset] Injected action.abs_pose stats{_ps} from traj_stats.json, shape={_abs_shape}")

        for transform in getattr(self.transforms, "transforms", []):
            prepare_fn = getattr(transform, "prepare_dataset", None)
            if callable(prepare_fn):
                prepare_fn(self)
        self.set_transforms_metadata(self.metadata)
        self.set_epoch(0)

        rank0_print(f"Initialized dataset {self.dataset_name} with {embodiment_tag}")

        # LeRobot-specific config
        self._lerobot_modality_meta = self._get_lerobot_modality_meta()
        self._lerobot_info_meta = self._get_lerobot_info_meta()
        self._episode_extras = self._get_episode_extras()
        self._data_path_pattern = self._get_data_path_pattern()
        self._video_path_pattern = self._get_video_path_pattern()
        self._chunk_size = self._get_chunk_size()
        self._tasks = self._get_tasks()
        self.curr_traj_data = None
        self.curr_traj_id = None

        # Check if the dataset is valid
        self._check_integrity()

    @property
    def dataset_path(self) -> Path:
        """The path to the dataset that contains the METADATA_FILENAME file."""
        return self._dataset_path

    @property
    def metadata(self) -> DatasetMetadata:
        """The metadata for the dataset, loaded from metadata.json in the dataset directory"""
        return self._metadata

    @property
    def trajectory_ids(self) -> np.ndarray:
        """The trajectory IDs in the dataset, stored as a 1D numpy array of strings."""
        return self._trajectory_ids

    @property
    def trajectory_lengths(self) -> np.ndarray:
        """The trajectory lengths in the dataset, stored as a 1D numpy array of integers.
        The order of the lengths is the same as the order of the trajectory IDs.
        """
        return self._trajectory_lengths

    @property
    def all_steps(self) -> Sequence[tuple[int, int]]:
        """Episode and frame in catalogue order, indexed without expanding each frame."""
        return self._all_steps

    @property
    def modality_keys(self) -> dict:
        """The modality keys for the dataset. The keys are the modality names, and the values are the keys for each modality.

        Example: {
            "video": ["video.image_side_0", "video.image_side_1"],
            "state": ["state.eef_position", "state.eef_rotation"],
            "action": ["action.eef_position", "action.eef_rotation"],
            "language": ["language.human.task"],
            "timestamp": ["timestamp"],
            "reward": ["reward"],
        }
        """
        return self._modality_keys

    @property
    def deltas(self) -> dict[str, Delta]:
        """The deltas for the dataset. The keys are the modality.key, and the values are the Delta objects."""
        return self._deltas

    def _get_max_delta_index(self) -> int:
        """Calculate the maximum delta index across all modalities.
        Returns:
            int: The maximum delta index value.
        """
        max_delta_index = 0
        for delta in self.deltas.values():
            max_delta_index = max(max_delta_index, delta.get_max_delta())
        return max_delta_index

    @property
    def max_delta_index(self) -> int:
        """The maximum delta index across all modalities."""
        return self._max_delta_index

    @property
    def dataset_name(self) -> str:
        """The name of the dataset."""
        return self._dataset_name

    @property
    def lerobot_modality_meta(self) -> LeRobotModalityMetadata:
        """The metadata for the LeRobot dataset."""
        return self._lerobot_modality_meta

    @property
    def lerobot_info_meta(self) -> dict:
        """The metadata for the LeRobot dataset."""
        return self._lerobot_info_meta
    
    @property
    def episode_extras(self) -> dict:
        """The episode extras for the LeRobot dataset."""
        return self._episode_extras

    @property
    def data_path_pattern(self) -> str:
        """The path pattern for the LeRobot dataset."""
        return self._data_path_pattern

    @property
    def video_path_pattern(self) -> str:
        """The path pattern for the LeRobot dataset."""
        return self._video_path_pattern

    @property
    def chunk_size(self) -> int:
        """The chunk size for the LeRobot dataset."""
        return self._chunk_size

    @property
    def tasks(self) -> pd.DataFrame:
        """The tasks for the dataset."""
        return self._tasks

    def _get_metadata(self, embodiment_tag: EmbodimentTag) -> DatasetMetadata:
        """Get the metadata for the dataset.

        Returns:
            dict: The metadata for the dataset.
        """

        # 1. Modality metadata
        modality_meta_path = self.dataset_path / LE_ROBOT_MODALITY_FILENAME
        assert (
            modality_meta_path.exists()
        ), f"Please provide a {LE_ROBOT_MODALITY_FILENAME} file in {self.dataset_path}"

        # 1.1. State and action modalities
        simplified_modality_meta: dict[str, dict] = {}
        with open(modality_meta_path, "r") as f:
            le_modality_meta = LeRobotModalityMetadata.model_validate(json.load(f))
        for modality in ["state", "action"]:
            simplified_modality_meta[modality] = {}
            le_state_action_meta: dict[str, LeRobotStateActionMetadata] = getattr(
                le_modality_meta, modality
            )
            for subkey in le_state_action_meta:
                state_action_dtype = np.dtype(le_state_action_meta[subkey].dtype)
                if np.issubdtype(state_action_dtype, np.floating):
                    continuous = True
                else:
                    continuous = False
                simplified_modality_meta[modality][subkey] = {
                    "absolute": le_state_action_meta[subkey].absolute,
                    "rotation_type": le_state_action_meta[subkey].rotation_type,
                    "shape": [
                        le_state_action_meta[subkey].end - le_state_action_meta[subkey].start
                    ],
                    "continuous": continuous,
                }

        # 1.2. Video modalities
        le_info_path = self.dataset_path / LE_ROBOT_INFO_FILENAME
        assert (
            le_info_path.exists()
        ), f"Please provide a {LE_ROBOT_INFO_FILENAME} file in {self.dataset_path}"
        with open(le_info_path, "r") as f:
            le_info = json.load(f)
        simplified_modality_meta["video"] = {}
        for new_key in le_modality_meta.video:
            original_key = le_modality_meta.video[new_key].original_key
            if original_key is None:
                original_key = new_key
            le_video_meta = le_info["features"][original_key]
            height = le_video_meta["shape"][le_video_meta["names"].index("height")]
            width = le_video_meta["shape"][le_video_meta["names"].index("width")]
            # NOTE(FH): different lerobot dataset versions have different keys for the number of channels and fps
            try:
                channels = le_video_meta["shape"][le_video_meta["names"].index("channel")]
                fps = le_video_meta["video_info"]["video.fps"]
            except (ValueError, KeyError):
                # channels = le_video_meta["shape"][le_video_meta["names"].index("channels")]
                channels = le_video_meta["info"]["video.channels"]
                fps = le_video_meta["info"]["video.fps"]
            simplified_modality_meta["video"][new_key] = {
                "resolution": [width, height],
                "channels": channels,
                "fps": fps,
            }

        # 2. Dataset statistics
        stats_path = self.dataset_path / LE_ROBOT_STATS_FILENAME
        try:
            with open(stats_path, "r") as f:
                le_statistics = json.load(f)
            for stat in le_statistics.values():
                DatasetStatisticalValues.model_validate(stat)
        except (FileNotFoundError, ValidationError) as e:
            rank0_print(f"Failed to load dataset statistics: {e}")
            rank0_print(f"Calculating dataset statistics for {self.dataset_name}")
            # Get all parquet files in the dataset paths
            parquet_files = list((self.dataset_path).glob(LE_ROBOT_DATA_FILENAME))
            le_statistics = calculate_dataset_statistics(parquet_files)
            with open(stats_path, "w") as f:
                json.dump(le_statistics, f, indent=4)
        dataset_statistics = {}
        for our_modality in ["state", "action"]:
            dataset_statistics[our_modality] = {}
            for subkey in simplified_modality_meta[our_modality]:
                dataset_statistics[our_modality][subkey] = {}
                state_action_meta = le_modality_meta.get_key_meta(f"{our_modality}.{subkey}")
                assert isinstance(state_action_meta, LeRobotStateActionMetadata)
                le_modality = state_action_meta.original_key
                for stat_name in le_statistics[le_modality]:
                    indices = np.arange(
                        state_action_meta.start,
                        state_action_meta.end,
                    )
                    stat = np.array(le_statistics[le_modality][stat_name])
                    dataset_statistics[our_modality][subkey][stat_name] = stat[indices].tolist()

        # 3. Full dataset metadata
        metadata = DatasetMetadata(
            statistics=dataset_statistics,  # type: ignore
            modalities=simplified_modality_meta,  # type: ignore
            embodiment_tag=embodiment_tag,
        )

        return metadata

    def _get_trajectories(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the trajectories in the dataset."""
        # Get trajectory lengths, IDs, and whitelist from dataset metadata
        episode_path = self.dataset_path / LE_ROBOT_EPISODE_FILENAME
        with open(episode_path, "r") as f:
            episode_metadata = [json.loads(line) for line in f]
        trajectory_ids = []
        trajectory_lengths = []
        for episode in episode_metadata:
            trajectory_ids.append(episode["episode_index"])
            trajectory_lengths.append(episode["length"])
        return np.array(trajectory_ids), np.array(trajectory_lengths)

    def _get_modality_keys(self) -> dict:
        """Get the modality keys for the dataset.
        The keys are the modality names, and the values are the keys for each modality.
        See property `modality_keys` for the expected format.
        """
        modality_keys = defaultdict(list)
        for modality, config in self.modality_configs.items():
            modality_keys[modality] = config.modality_keys
        return modality_keys

    def _get_optional_modality_keys(self) -> set:
        """Get the set of optional modality keys that may not exist in all datasets."""
        optional_keys = set()
        for config in self.modality_configs.values():
            for key in getattr(config, 'optional_keys', []):
                optional_keys.add(key)
        return optional_keys

    def _get_deltas(self) -> dict[str, Delta]:
        """Restructure the delta indices to use modality.key as keys instead of just the modalities."""
        deltas: dict[str, Delta] = {}
        for config in self.modality_configs.values():
            delta = config.delta_indices
            if isinstance(delta, list):
                delta = ConstDelta(delta)
            for key in config.modality_keys:
                deltas[key] = delta
        return deltas

    def _get_lerobot_modality_meta(self) -> LeRobotModalityMetadata:
        """Get the metadata for the LeRobot dataset."""
        modality_meta_path = self.dataset_path / LE_ROBOT_MODALITY_FILENAME
        assert (
            modality_meta_path.exists()
        ), f"Please provide a {LE_ROBOT_MODALITY_FILENAME} file in {self.dataset_path}"
        with open(modality_meta_path, "r") as f:
            modality_meta = LeRobotModalityMetadata.model_validate(json.load(f))
        return modality_meta

    def _get_lerobot_info_meta(self) -> dict:
        """Get the metadata for the LeRobot dataset."""
        info_meta_path = self.dataset_path / LE_ROBOT_INFO_FILENAME
        with open(info_meta_path, "r") as f:
            info_meta = json.load(f)
        return info_meta

    def _get_episode_extras(self) -> dict | None:
        extras_path = self.dataset_path / LE_ROBOT_EPISODE_EXTRAS_FILENAME
        if not extras_path.exists():
            rank0_print(f"[Warning] {LE_ROBOT_EPISODE_EXTRAS_FILENAME} not found in {self.dataset_path}, episode_extras will be set to None.")
            return None
        episode_extras = {}
        if not extras_path.exists():
            return episode_extras
        with open(extras_path, "r") as f:
            for line in f:
                extra = json.loads(line)
                episode_extras[extra["episode_index"]] = extra
        return episode_extras

    def _get_data_path_pattern(self) -> str:
        """Get the data path pattern for the LeRobot dataset."""
        return self.lerobot_info_meta["data_path"]

    def _get_video_path_pattern(self) -> str:
        """Get the video path pattern for the LeRobot dataset."""
        return self.lerobot_info_meta["video_path"]

    def _get_chunk_size(self) -> int:
        """Get the chunk size for the LeRobot dataset."""
        return self.lerobot_info_meta["chunks_size"]

    def _get_tasks(self) -> pd.DataFrame:
        """Get the tasks for the dataset."""
        tasks_path = self.dataset_path / LE_ROBOT_TASKS_FILENAME
        with open(tasks_path, "r") as f:
            tasks = [json.loads(line) for line in f]
        df = pd.DataFrame(tasks)
        return df.set_index("task_index")

    def _check_integrity(self):
        """Use the config to check if the keys are valid and detect silent data corruption."""
        ERROR_MSG_HEADER = f"Error occurred in initializing dataset {self.dataset_name}:\n"

        for modality_config in self.modality_configs.values():
            for key in modality_config.modality_keys:
                if key == "lapa_action" or key == "dream_actions":
                    continue  # no need for any metadata for lapa actions because it comes normalized
                # Check if the key is valid
                if key == "action.task_progress":
                    continue

                try:
                    self.lerobot_modality_meta.get_key_meta(key)
                except Exception as e:
                    if key in getattr(self, '_optional_modality_keys', set()):
                        continue
                    raise ValueError(
                        ERROR_MSG_HEADER + f"Unable to find key {key} in modality metadata:\n{e}"
                    )

    def set_transforms_metadata(self, metadata: DatasetMetadata):
        """Set the metadata for the transforms. This is useful for transforms that need to know the metadata, such as the normalization values."""
        self.transforms.set_metadata(metadata)

    def set_epoch(self, epoch: int):
        """Set the epoch for the dataset.

        Args:
            epoch (int): The epoch to set.
        """
        self.epoch = int(epoch)
        self._shared_epoch.fill_(self.epoch)

    def _build_sample_meta(self, trajectory_id: int, base_index: int) -> dict:
        meta = {
            "kind": "trajectory",
            "execution": "map",
            "source": str(self.dataset_name),
            "dataset_name": str(self.dataset_name),
            "dataset_path": str(self.dataset_path),
            "trajectory_id": int(trajectory_id),
            "base_index": int(base_index),
            "embodiment_tag": str(self.tag),
        }
        if self.metadata.modalities.video:
            try:
                first_video_key = next(iter(self.metadata.modalities.video))
                meta["fps"] = self.metadata.modalities.video[first_video_key].fps
            except Exception:
                pass
        return meta

    def __len__(self) -> int:
        """Get the total number of data points in the dataset.

        Returns:
            int: the total number of data points in the dataset.
        """
        return len(self.all_steps)

    def __str__(self) -> str:
        """Get the description of the dataset."""
        return f"{self.dataset_name} ({len(self)} steps)"

    def __getitem__(self, index: int) -> dict:
        """Get the data for a single step in a trajectory.

        Args:
            index (int): The index of the step to get.

        Returns:
            dict: The data for the step.
        """
        self.epoch = int(self._shared_epoch.item())
        trajectory_id, base_index = self.all_steps[index]
        data = self.transforms(
            self.get_step_data(trajectory_id, base_index),
            trajectory_id=trajectory_id,
            base_index=base_index,
            dataset=self,
        )

        episode_extra = None
        if self.episode_extras is not None:
            episode_extra = self.episode_extras.get(trajectory_id, {})
        if episode_extra:
            # update keys values into data except episode_index
            for key, value in episode_extra.items():
                if key != "episode_index":
                    if isinstance(value, list):
                        arr = np.array(value)
                        if arr.dtype != object:
                            value = arr
                    data[key] = value
        
        # Inject FPS info if available
        if self.metadata.modalities.video:
            try:
                # Get the first video modality's FPS
                first_video_key = next(iter(self.metadata.modalities.video))
                data["fps"] = self.metadata.modalities.video[first_video_key].fps
            except Exception:
                pass

        existing_meta = data.get("sample_meta") if isinstance(data.get("sample_meta"), dict) else {}
        data["sample_meta"] = {
            **self._build_sample_meta(trajectory_id, base_index),
            "sample_index": int(index),
            **existing_meta,
            TRAINING_RNG_KEY_FIELD: make_training_rng_key(
                training_seed=self.seed,
                logical_epoch=self.epoch,
                component_name="trajectory",
                component_index=0,
                source_identity={
                    "trajectory_id": int(trajectory_id),
                    "base_index": int(base_index),
                },
                sampling_cycle=0,
            ),
        }

        return data

    def get_step_data(self, trajectory_id: int, base_index: int) -> dict:
        """Get the RAW data for a single step in a trajectory. No transforms are applied.

        Args:
            trajectory_id (int): The name of the trajectory.
            base_index (int): The base step index in the trajectory.

        Returns:
            dict: The RAW data for the step.

        Example return:
            {
                "video": {
                    "video.image_side_0": [B, T, H, W, C],
                    "video.image_side_1": [B, T, H, W, C],
                },
                "state": {
                    "state.eef_position": [B, T, state_dim],
                    "state.eef_rotation": [B, T, state_dim],
                },
                "action": {
                    "action.eef_position": [B, T, action_dim],
                    "action.eef_rotation": [B, T, action_dim],
                },
            }
        """
        data = {}
        # Get the data for all modalities
        # this is a pd.DataFrame from the parquet file for the trajectory
        self.curr_traj_data = self.get_trajectory_data(trajectory_id)

        for modality in self.modality_keys:
            # Get the data corresponding to each key in the modality
            for key in self.modality_keys[modality]:
                try:
                    data[key] = self.get_data_by_modality(trajectory_id, modality, key, base_index)
                except Exception:
                    if key in getattr(self, '_optional_modality_keys', set()):
                        data[key] = [""]
                    else:
                        raise

        if self._emit_discrete_action_target:
            from enactive.data.common.discrete_action import (
                discrete_action_forward_threshold_m,
                discrete_action_positive_yaw_action,
                discrete_action_turn_threshold_deg,
                infer_discrete_action_from_pose_pair,
            )

            state_col = self.curr_traj_data["observation.state"]
            step = min(max(int(base_index), 0), len(state_col) - 1)
            next_step = min(step + 1, len(state_col) - 1)
            data["discrete_action_target"] = np.int64(
                infer_discrete_action_from_pose_pair(
                    np.asarray(state_col.iloc[step], dtype=np.float64),
                    np.asarray(state_col.iloc[next_step], dtype=np.float64),
                    forward_threshold_m=discrete_action_forward_threshold_m(),
                    turn_threshold_deg=discrete_action_turn_threshold_deg(),
                    positive_yaw_action=discrete_action_positive_yaw_action(),
                )
            )
        return data

    def get_trajectory_data(self, trajectory_id: int) -> pd.DataFrame:
        """Get the data for a trajectory."""
        if self.curr_traj_id == trajectory_id and self.curr_traj_data is not None:
            return self.curr_traj_data
        else:
            # dataset was splited into chunks of self.chunk_size episodes
            # we have to find the chunk index for the episode index (trajectory_id // chunk_size)
            chunk_index = self.get_episode_chunk(trajectory_id)
            parquet_path = self.dataset_path / self.data_path_pattern.format(
                episode_chunk=chunk_index, episode_index=trajectory_id
            )
            assert parquet_path.exists(), f"Parquet file not found at {parquet_path}"
            trajectory_data = pd.read_parquet(parquet_path)
            self.curr_traj_id = trajectory_id
            self.curr_traj_data = trajectory_data

            # Update Deltas with current trajectory data
            unique_deltas = set(self.deltas.values())
            for delta in unique_deltas:
                delta.set_dataset_and_traj(self, self.curr_traj_id)

            return self.curr_traj_data

    def get_trajectory_index(self, trajectory_id: int) -> int:
        """Get the index of the trajectory in the dataset by the trajectory ID.
        This is useful when you need to get the trajectory length corresponding to the trajectory ID.

        Args:
            trajectory_id (str): The ID of the trajectory.

        Returns:
            int: The index of the trajectory in the dataset.
        """
        trajectory_indices = np.where(self.trajectory_ids == trajectory_id)[0]
        if len(trajectory_indices) != 1:
            raise ValueError(
                f"Error finding trajectory index for {trajectory_id}, found {trajectory_indices=}"
            )
        return trajectory_indices[0]

    def get_episode_chunk(self, ep_index: int) -> int:
        """Get the chunk index for an episode index."""
        return ep_index // self.chunk_size

    def retrieve_data_and_pad(
        self,
        array: np.ndarray,
        step_indices: np.ndarray,
        max_length: int,
        padding_strategy: str = "first_last",
    ) -> np.ndarray:
        """Retrieve the data from the dataset and pad it if necessary.
        Args:
            array (np.ndarray): The array to retrieve the data from.
            step_indices (np.ndarray): The step indices to retrieve the data for.
            max_length (int): The maximum length of the data.
            padding_strategy (str): The padding strategy, either "first" or "last".
        """
        # Get the padding indices
        front_padding_indices = step_indices < 0
        end_padding_indices = step_indices >= max_length
        padding_positions = np.logical_or(front_padding_indices, end_padding_indices)
        # Retrieve the data with the non-padding indices
        # If there exists some padding, Given T step_indices, the shape of the retrieved data will be (T', ...) where T' < T
        raw_data = array[step_indices[~padding_positions]]
        assert isinstance(raw_data, np.ndarray), f"{type(raw_data)=}"
        # This is the shape of the output, (T, ...)
        if raw_data.ndim == 1:
            expected_shape = (len(step_indices),)
        else:
            expected_shape = (len(step_indices), *array.shape[1:])

        # Pad the data
        output = np.zeros(expected_shape)
        # Assign the non-padded data
        output[~padding_positions] = raw_data
        # If there exists some padding, pad the data
        if padding_positions.any():
            if padding_strategy == "first_last":
                # Use first / last step data to pad
                front_padding_data = array[0]
                end_padding_data = array[-1]
                output[front_padding_indices] = front_padding_data
                output[end_padding_indices] = end_padding_data
            elif padding_strategy == "zero":
                # Use zero padding
                output[padding_positions] = 0
            else:
                raise ValueError(f"Invalid padding strategy: {padding_strategy}")
        return output

    def get_video_path(self, trajectory_id: int, key: str) -> Path:
        chunk_index = self.get_episode_chunk(trajectory_id)
        original_key = self.lerobot_modality_meta.video[key].original_key
        if original_key is None:
            original_key = key
        video_filename = self.video_path_pattern.format(
            episode_chunk=chunk_index, episode_index=trajectory_id, video_key=original_key
        )
        return self.dataset_path / video_filename

    def get_video(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
    ) -> np.ndarray:
        """Get the video frames for a trajectory by a base index.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (str): The ID of the trajectory.
            key (str): The key of the video.
            base_index (int): The base index of the trajectory.

        Returns:
            np.ndarray: The video frames for the trajectory and frame indices. Shape: (T, H, W, C)
        """
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        max_length = self.trajectory_lengths[trajectory_index]

        # Get the step indices
        delta = self.deltas[key]
        step_indices = delta.get_indices("video", key, base_index, max_length)
        return self._fetch_video(trajectory_id, key, step_indices)

    def _fetch_video(self, trajectory_id: int, key: str, step_indices: np.ndarray) -> np.ndarray:
        # Ensure the indices are within the valid range
        # This is equivalent to padding the video with extra frames at the beginning and end
        trajectory_index = self.get_trajectory_index(trajectory_id)
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, self.trajectory_lengths[trajectory_index] - 1)
        assert key.startswith("video."), f"Video key must start with 'video.', got {key}"
        # Get the sub-key
        key_sub = key.replace("video.", "")
        video_path = self.get_video_path(trajectory_id, key_sub)
        # Get the action/state timestamps for each frame in the video
        assert self.curr_traj_data is not None, f"No data found for {trajectory_id=}"
        assert "timestamp" in self.curr_traj_data.columns, f"No timestamp found in {trajectory_id=}"
        timestamp: np.ndarray = self.curr_traj_data["timestamp"].to_numpy()
        # Get the corresponding video timestamps from the step indices
        video_timestamp = timestamp[step_indices]

        # print(f"getting video from {video_path},  timestamp: {video_timestamp} kwargs: {self.video_backend_kwargs}")
        return get_frames_by_timestamps(
            video_path.as_posix(),
            video_timestamp,
            video_backend=self.video_backend,
            video_backend_kwargs=self.video_backend_kwargs,
            reader_cache=worker_video_readers(),
        )

    def get_state_or_action(
        self,
        trajectory_id: int,
        modality: str,
        key: str,
        base_index: int,
    ) -> np.ndarray:
        """Get the state or action data for a trajectory by a base index.
        If the step indices are out of range, pad with the data:
            if the data is stored in absolute format, pad with the first or last step data;
            otherwise, pad with zero.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (int): The ID of the trajectory.
            modality (str): The modality of the data.
            key (str): The key of the data.
            base_index (int): The base index of the trajectory.

        Returns:
            np.ndarray: The data for the trajectory and step indices.
        """
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        # Get the maximum length of the trajectory
        max_length = self.trajectory_lengths[trajectory_index]

        # Get the step indices
        delta = self.deltas[key]
        step_indices = delta.get_indices(modality, key, base_index, max_length)
        return self._fetch_state_or_action(trajectory_id, modality, key, step_indices, max_length)

    def _fetch_state_or_action(self, trajectory_id: int, modality: str, key: str, step_indices: np.ndarray, max_length: int) -> np.ndarray:
        # this handles action.task_progress if specified
        if key == "action.task_progress":
            # Get frame_index array and apply proper bounds checking and padding
            frame_index_array = self.curr_traj_data["frame_index"].to_numpy()
            # Use retrieve_data_and_pad to handle out-of-bounds indices
            frame_index = self.retrieve_data_and_pad(
                array=frame_index_array,
                step_indices=step_indices,
                max_length=max_length,
                padding_strategy="first_last",  # Use first/last for task progress
            )
            progress = _normalized_task_progress(frame_index, max_length)
            progress = progress.reshape(-1, 1)
            return progress

        assert key.startswith(modality + "."), f"{key} must start with {modality + '.'}, got {key}"
        # Get the sub-key, e.g. state.joint_angles -> joint_angles
        key = key.replace(modality + ".", "")
        # Get the lerobot key
        le_state_or_action_cfg = getattr(self.lerobot_modality_meta, modality)
        le_key = le_state_or_action_cfg[key].original_key
        if le_key is None:
            le_key = key
        # Get the data array, shape: (T, D)
        assert self.curr_traj_data is not None, f"No data found for {trajectory_id=}"
        assert le_key in self.curr_traj_data.columns, f"No {le_key} found in {trajectory_id=}"
        data_array: np.ndarray = np.stack(self.curr_traj_data[le_key])  # type: ignore
        if data_array.ndim == 1:
            assert (
                data_array.shape[0] == max_length
            ), f"Expected 1D array with length {max_length}, got {data_array.shape} array"
            data_array = data_array.reshape(-1, 1)
        assert data_array.ndim == 2, f"Expected 2D array, got {data_array.shape} array"
        le_indices = np.arange(
            le_state_or_action_cfg[key].start,
            le_state_or_action_cfg[key].end,
        )
        data_array = data_array[:, le_indices]
        # Get the state or action configuration
        state_or_action_cfg = getattr(self.metadata.modalities, modality)[key]

        # Pad the data
        # print(f"state_or_action_cfg.absolute: {state_or_action_cfg.absolute}")
        return self.retrieve_data_and_pad(
            array=data_array,
            step_indices=step_indices,
            max_length=max_length,
            padding_strategy="first_last" if state_or_action_cfg.absolute else "zero",
        )

    def get_language(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
    ) -> list[str]:
        """Get the language annotation data for a trajectory by step indices.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (int): The ID of the trajectory.
            key (str): The key of the annotation.
            base_index (int): The base index of the trajectory.

        Returns:
            list[str]: The annotation data for the trajectory and step indices. If no matching data is found, return empty strings.
        """
        assert self.curr_traj_data is not None, f"No data found for {trajectory_id=}"
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)  # trajectory_id is identity of the trajectory, trajectory_index is the index in self.trajectory_ids
        # Get the maximum length of the trajectory
        max_length = self.trajectory_lengths[trajectory_index]

        # Get the step indices
        delta = self.deltas[key]
        step_indices = delta.get_indices("language", key, base_index, max_length)
        return self._fetch_language(trajectory_id, key, step_indices, max_length)

    def _fetch_language(self, trajectory_id: int, key: str, step_indices: np.ndarray, max_length: int) -> list[str]:
        # Get the end times corresponding to the closest indices
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, max_length - 1)
        # Get the annotations
        task_indices: list[int] = []
        assert key.startswith(
            "annotation."
        ), f"Language key must start with 'annotation.', got {key}"
        subkey = key.replace("annotation.", "")
        annotation_meta = self.lerobot_modality_meta.annotation
        assert annotation_meta is not None, f"Annotation metadata is None for {subkey}"
        assert (
            subkey in annotation_meta
        ), f"Annotation key {subkey} not found in metadata, available annotation keys: {annotation_meta.keys()}"
        subkey_meta = annotation_meta[subkey]
        original_key = subkey_meta.original_key
        if original_key is None:
            original_key = key
        for i in range(len(step_indices)):
            task_indices.append(self.curr_traj_data[original_key][step_indices[i]].item())
        return self.tasks.loc[task_indices]["task"].tolist()

    def get_extra(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
    ):
        """Get extra data for a trajectory by base index, respecting delta_indices.

        Args:
            trajectory_id (int): The ID of the trajectory.
            key (str): The key of the extra data (e.g. "extra.cot").
            base_index (int): The base index of the trajectory.

        Returns:
            For str columns: list[str]
            For numeric columns: np.ndarray
        """
        trajectory_index = self.get_trajectory_index(trajectory_id)
        max_length = self.trajectory_lengths[trajectory_index]
        delta = self.deltas[key]
        step_indices = delta.get_indices("extra", key, base_index, max_length)
        return self._fetch_extra(key, step_indices, max_length)

    def _fetch_extra(self, key: str, step_indices: np.ndarray, max_length: int):
        assert self.curr_traj_data is not None, "No data found for current trajectory"
        assert key in self.curr_traj_data.columns, f"Column {key} not found in parquet"
        column = self.curr_traj_data[key]

        # Determine type from first element
        sample = column.iloc[0]
        is_str = isinstance(sample, str)

        # Identify out-of-bounds indices
        front_pad = step_indices < 0
        end_pad = step_indices >= max_length
        valid = ~(front_pad | end_pad)

        if is_str:
            result = []
            for i, idx in enumerate(step_indices):
                if valid[i]:
                    result.append(column.iloc[idx])
                else:
                    result.append("")
            return result
        else:
            # Numeric types: int / float / array
            valid_indices = step_indices[valid]
            if len(valid_indices) > 0:
                stacked = np.stack([np.asarray(column.iloc[idx]) for idx in valid_indices])
            else:
                s = np.asarray(sample)
                stacked = np.zeros((0, *s.shape))

            # Build output with zero-padding for out-of-bounds
            if stacked.ndim == 1:
                output = np.zeros(len(step_indices))
            else:
                output = np.zeros((len(step_indices), *stacked.shape[1:]))
            output[valid] = stacked
            return output

    def get_data_by_modality(
        self,
        trajectory_id: int,
        modality: str,
        key: str,
        base_index: int,
    ):
        """Get the data corresponding to the modality for a trajectory by a base index.
        This method will call the corresponding helper method based on the modality.
        See the helper methods for more details.
        NOTE: For the language modality, the data is padded with empty strings if no matching data is found.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (int): The ID of the trajectory.
            modality (str): The modality of the data.
            key (str): The key of the data.
            base_index (int): The base index of the trajectory.
        """
        # extra.* keys always use get_extra regardless of which modality config they belong to
        if key.startswith("extra."):
            return self.get_extra(trajectory_id, key, base_index)
        elif modality == "video":
            return self.get_video(trajectory_id, key, base_index)
        elif modality == "state" or modality == "action":
            return self.get_state_or_action(trajectory_id, modality, key, base_index)
        elif modality == "language":
            return self.get_language(trajectory_id, key, base_index)
        elif modality == "extra":
            return self.get_extra(trajectory_id, key, base_index)
        else:
            raise ValueError(f"Invalid modality: {modality}")


class LeRobotMixtureDataset(Dataset):
    """A finite exhaustive view over multiple datasets."""

    def __init__(
        self,
        datasets: Sequence[LeRobotSingleDataset],
        mode: str,
        seed: int = 42,
        sampling_mode: str = "exhaustive",
        sample_fractions: Sequence[float] | None = None,
        metadata_config: dict = {
            "percentile_mixing_method": "min_max",
        },
        *,
        shuffle_indices: bool = True,
    ):
        """
        Initialize the mixture dataset.

        Args:
            datasets: Source datasets to exhaust once per epoch.
            mode (str): If "train", __getitem__ will return different samples every epoch; if "val" or "test", __getitem__ will return the same sample every epoch.
            seed (int): Random seed for sampling.
        """
        if not datasets:
            raise ValueError("LeRobotMixtureDataset requires at least one dataset")
        self.datasets = list(datasets)
        self.seed = seed
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.mode = mode
        self.sampling_mode = normalize_sampling_mode({"mode": sampling_mode})
        self.shuffle_indices = shuffle_indices
        if sample_fractions is None:
            sample_fractions = [1.0] * len(self.datasets)
        if len(sample_fractions) != len(self.datasets):
            raise ValueError("sample_fractions must align with datasets")
        self._sample_fractions = np.asarray(
            [
                source_sample_fraction({"sample_fraction": fraction})
                for fraction in sample_fractions
            ],
            dtype=np.float64,
        )

        # Set properties for sampling

        # 1. Dataset lengths
        self._source_lengths = np.array(
            [len(dataset) for dataset in self.datasets],
            dtype=np.int64,
        )
        self._dataset_lengths = np.array(
            [
                effective_sample_count(source_size, fraction)
                for source_size, fraction in zip(
                    self._source_lengths,
                    self._sample_fractions,
                )
            ],
            dtype=np.int64,
        )
        self._selection_permutations = [
            affine_permutation(
                int(source_size),
                np.random.SeedSequence([self.seed, index, 0x53554253]),
                shuffle=shuffle_indices or self._sample_fractions[index] < 1.0,
            )
            for index, source_size in enumerate(self._source_lengths)
        ]

        self._dataset_epoch_counts = self._dataset_lengths.copy()
        if int(self._dataset_epoch_counts.sum()) <= 0:
            raise ValueError("LeRobotMixtureDataset requires non-empty source data")
        self._dataset_sample_proportions = self._dataset_epoch_counts.astype(np.float64)
        self._dataset_sample_proportions /= self._dataset_sample_proportions.sum()
        self._cumulative_lengths = np.cumsum(self._dataset_epoch_counts)
        self._permutation_multiplier = 1
        self._permutation_offset = 0
        self._component_permutations: dict[tuple[int, int], tuple[int, int]] = {}

        # Set the epoch and sample the first epoch
        self.set_epoch(0)

        self.update_metadata(metadata_config)

    @property
    def dataset_lengths(self) -> np.ndarray:
        """The lengths of each dataset."""
        return self._dataset_lengths

    @property
    def dataset_sample_proportions(self) -> np.ndarray:
        """The effective sample proportion of each dataset."""
        return self._dataset_sample_proportions

    def __str__(self) -> str:
        dataset_descriptions = []
        for dataset, proportion in zip(self.datasets, self.dataset_sample_proportions):
            dataset_description = {
                "Dataset": str(dataset),
                "Sample proportion": float(proportion),
            }
            dataset_descriptions.append(dataset_description)
        return json.dumps({"Mixture dataset": dataset_descriptions}, indent=2)

    def sampling_contract(self) -> dict:
        return {
            "mode": self.sampling_mode,
            "epoch_size": len(self),
            "components": [
                {
                    "source_size": int(source_size),
                    "sample_fraction": float(sample_fraction),
                    "effective_size": int(effective_size),
                    "epoch_samples": int(epoch_samples),
                }
                for source_size, sample_fraction, effective_size, epoch_samples in zip(
                    self._source_lengths,
                    self._sample_fractions,
                    self._dataset_lengths,
                    self._dataset_epoch_counts,
                )
            ],
        }

    def set_epoch(self, epoch: int):
        """Set the epoch for the dataset.

        Args:
            epoch (int): The epoch to set.
        """
        self._shared_epoch.fill_(int(epoch))
        self._refresh_schedule(int(epoch))

    def _refresh_schedule(self, epoch: int) -> None:
        self.epoch = epoch
        self._permutation_multiplier, self._permutation_offset = affine_permutation(
            len(self), np.random.SeedSequence([self.seed, int(epoch), 0x4D4150]), shuffle=self.shuffle_indices,
        )
        self._component_permutations.clear()

    def sample_step(self, index: int) -> tuple[LeRobotSingleDataset, int, int, int]:
        """Resolve one exhaustive global mixture index."""
        epoch = int(self._shared_epoch.item())
        if epoch != self.epoch:
            self._refresh_schedule(epoch)
        index = int(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        index = (
            self._permutation_multiplier * index + self._permutation_offset
        ) % len(self)
        dataset_index = int(np.searchsorted(self._cumulative_lengths, index, side="right"))
        dataset = self.datasets[dataset_index]
        component_start = 0 if dataset_index == 0 else int(self._cumulative_lengths[dataset_index - 1])
        component_position = index - component_start
        effective_length = int(self._dataset_lengths[dataset_index])
        cycle, cycle_position = divmod(component_position, effective_length)
        permutation = self._component_permutations.get((dataset_index, cycle))
        if permutation is None:
            permutation = affine_permutation(
                effective_length,
                np.random.SeedSequence(
                    [self.seed, int(self.epoch), dataset_index, cycle, 0x434F4D50]
                ),
                shuffle=self.shuffle_indices,
            )
            if len(self._component_permutations) >= 4096:
                self._component_permutations.pop(next(iter(self._component_permutations)))
            self._component_permutations[(dataset_index, cycle)] = permutation
        multiplier, offset = permutation
        selected_position = (multiplier * cycle_position + offset) % effective_length
        selection_multiplier, selection_offset = self._selection_permutations[dataset_index]
        sample_index = (
            selection_multiplier * selected_position + selection_offset
        ) % int(self._source_lengths[dataset_index])
        trajectory_id, base_index = dataset.all_steps[sample_index]
        return dataset, trajectory_id, base_index, dataset_index

    def __getitem__(self, index: int) -> dict:
        """Get the data for a single trajectory and start index.

        Args:
            index (int): The index of the trajectory to get.

        Returns:
            dict: The data for the trajectory and start index.
        """
        dataset, trajectory_name, step, dataset_index = self.sample_step(index)
        data = dataset.transforms(
            dataset.get_step_data(trajectory_name, step),
            trajectory_id=trajectory_name,
            base_index=step,
            dataset=dataset,
        )
        existing_meta = data.get("sample_meta") if isinstance(data.get("sample_meta"), dict) else {}
        data["sample_meta"] = {
            **dataset._build_sample_meta(trajectory_name, step),
            "sample_index": int(index),
            "mixture_dataset_index": int(dataset_index),
            **existing_meta,
            TRAINING_RNG_KEY_FIELD: make_training_rng_key(
                training_seed=self.seed,
                logical_epoch=self.epoch,
                component_name="trajectory",
                component_index=dataset_index,
                source_identity={
                    "trajectory_id": int(trajectory_name),
                    "base_index": int(step),
                },
                sampling_cycle=0,
            ),
        }
        return data

    def __len__(self) -> int:
        """Get the length of a single epoch in the mixture.

        Returns:
            int: The length of a single epoch in the mixture.
        """
        return int(self._dataset_epoch_counts.sum())

    @staticmethod
    def compute_overall_statistics(
        per_task_stats: list[dict[str, dict[str, list[float] | np.ndarray]]],
        dataset_sample_proportions: list[float] | np.ndarray,
        percentile_mixing_method: str = "weighted_average",
    ) -> dict[str, dict[str, list[float]]]:
        """
        Computes overall statistics using each dataset's effective sample proportion.

        Args:
            per_task_stats: List of per-task statistics.
            Example format of one element in the per-task statistics list:
                {
                    "state.gripper": {
                        "min": [...],
                        "max": [...],
                        "mean": [...],
                        "std": [...],
                        "q01": [...],
                        "q99": [...],
                    },
                    ...
                }
            dataset_sample_proportions: Effective sample proportions for each task.
            percentile_mixing_method: The method to mix the percentiles, either "weighted_average" or "weighted_std".

        Returns:
            A dict of overall statistics per modality.
        """
        # Normalize the sample weights to sum to 1
        dataset_sample_proportions = np.array(dataset_sample_proportions)
        normalized_weights = dataset_sample_proportions / dataset_sample_proportions.sum()

        # Initialize overall statistics dict
        overall_stats: dict[str, dict[str, list[float]]] = {}

        # Get the list of modality keys
        modality_keys = per_task_stats[0].keys()

        for modality in modality_keys:
            # Shape of stats: (D,) for standard or (T, D) for per-step
            stats_shape = np.array(per_task_stats[0][modality]["mean"]).shape

            # Initialize accumulators for means and variances
            weighted_means = np.zeros(stats_shape)
            weighted_squares = np.zeros(stats_shape)

            # Collect min, max, q01, q99 from all tasks
            min_list = []
            max_list = []
            q01_list = []
            q99_list = []

            for task_idx, task_stats in enumerate(per_task_stats):
                w_i = normalized_weights[task_idx]
                stats = task_stats[modality]
                means = np.array(stats["mean"])
                stds = np.array(stats["std"])

                # Update weighted sums for mean and variance
                weighted_means += w_i * means
                weighted_squares += w_i * (stds**2 + means**2)

                # Collect min, max, q01, q99
                min_list.append(stats["min"])
                max_list.append(stats["max"])
                q01_list.append(stats["q01"])
                q99_list.append(stats["q99"])

            # Compute overall mean
            overall_mean = weighted_means.tolist()

            # Compute overall variance and std deviation
            overall_variance = weighted_squares - weighted_means**2
            overall_std = np.sqrt(overall_variance).tolist()

            # Compute overall min and max per dimension
            overall_min = np.min(np.array(min_list), axis=0).tolist()
            overall_max = np.max(np.array(max_list), axis=0).tolist()

            # Compute overall q01 and q99 per dimension
            # Use weighted average of per-task quantiles
            q01_array = np.array(q01_list)
            q99_array = np.array(q99_list)
            if percentile_mixing_method == "weighted_average":
                weighted_q01 = np.average(q01_array, axis=0, weights=normalized_weights).tolist()
                weighted_q99 = np.average(q99_array, axis=0, weights=normalized_weights).tolist()
                # std_q01 = np.std(q01_array, axis=0).tolist()
                # std_q99 = np.std(q99_array, axis=0).tolist()
                # print(modality)
                # print(f"{std_q01=}, {std_q99=}")
                # print(f"{weighted_q01=}, {weighted_q99=}")
            elif percentile_mixing_method == "min_max":
                weighted_q01 = np.min(q01_array, axis=0).tolist()
                weighted_q99 = np.max(q99_array, axis=0).tolist()
            else:
                raise ValueError(f"Invalid percentile mixing method: {percentile_mixing_method}")

            # Store the overall statistics for the modality
            overall_stats[modality] = {
                "min": overall_min,
                "max": overall_max,
                "mean": overall_mean,
                "std": overall_std,
                "q01": weighted_q01,
                "q99": weighted_q99,
            }

        return overall_stats

    @staticmethod
    def merge_metadata(
        metadatas: list[DatasetMetadata],
        dataset_sample_proportions: list[float],
        percentile_mixing_method: str,
    ) -> DatasetMetadata:
        """Merge multiple metadata into one."""
        # Convert to dicts
        metadata_dicts = [metadata.model_dump(mode="json") for metadata in metadatas]
        # Create a new metadata dict
        merged_metadata = {}

        # Check all metadata have the same embodiment tag
        assert all(
            metadata.embodiment_tag == metadatas[0].embodiment_tag for metadata in metadatas
        ), "All metadata must have the same embodiment tag"
        merged_metadata["embodiment_tag"] = metadatas[0].embodiment_tag

        # Merge the dataset statistics
        dataset_statistics = {}
        dataset_statistics["state"] = LeRobotMixtureDataset.compute_overall_statistics(
            per_task_stats=[m["statistics"]["state"] for m in metadata_dicts],
            dataset_sample_proportions=dataset_sample_proportions,
            percentile_mixing_method=percentile_mixing_method,
        )
        dataset_statistics["action"] = LeRobotMixtureDataset.compute_overall_statistics(
            per_task_stats=[m["statistics"]["action"] for m in metadata_dicts],
            dataset_sample_proportions=dataset_sample_proportions,
            percentile_mixing_method=percentile_mixing_method,
        )
        merged_metadata["statistics"] = dataset_statistics

        # Merge the modality configs
        modality_configs = defaultdict(set)
        for metadata in metadata_dicts:
            for modality, configs in metadata["modalities"].items():
                modality_configs[modality].add(json.dumps(configs))
        merged_metadata["modalities"] = {}
        for modality, configs in modality_configs.items():
            if modality == "video" and len(configs) > 1:
                merged_video_conf = {}
                loaded_configs = [json.loads(c) for c in configs]
                all_keys = set().union(*[c.keys() for c in loaded_configs])
                for key in all_keys:
                    active_configs = [c[key] for c in loaded_configs if key in c]
                    base_config = active_configs[0].copy()

                    # Check strict consistency for fps and channels
                    base_fps = base_config["fps"]
                    base_channels = base_config["channels"]
                    for c in active_configs:
                        if c["fps"] != base_fps:
                            raise ValueError(
                                f"Multiple FPS found for video key '{key}': {base_fps} vs {c['fps']}. "
                                "Only resolution is allowed to vary."
                            )
                        if c["channels"] != base_channels:
                            raise ValueError(
                                f"Multiple channels found for video key '{key}': {base_channels} vs {c['channels']}. "
                                "Only resolution is allowed to vary."
                            )
                    
                    all_resolutions = set()
                    for c in active_configs:
                        res = c["resolution"]
                        if len(res) > 0 and isinstance(res[0], list):
                            for r in res:
                                all_resolutions.add(tuple(r))
                        else:
                            all_resolutions.add(tuple(res))
                    
                    sorted_resolutions = sorted(list(all_resolutions))
                    if len(sorted_resolutions) == 1:
                        base_config["resolution"] = list(sorted_resolutions[0])
                    else:
                        base_config["resolution"] = [list(r) for r in sorted_resolutions]
                    
                    merged_video_conf[key] = base_config
                merged_metadata["modalities"][modality] = merged_video_conf
            else:
                # Check that all modality configs correspond to the same tag matches
                assert (
                    len(configs) == 1
                ), f"Multiple modality configs for modality {modality}: {list(configs)}"
                merged_metadata["modalities"][modality] = json.loads(configs.pop())

        return DatasetMetadata.model_validate(merged_metadata)

    def update_metadata(self, metadata_config: dict) -> None:
        """Merge multiple metadatas into one and set the transforms with the merged metadata.

        Args:
            metadata_config (dict): Configuration for the metadata.
                "percentile_mixing_method": The method to mix the percentiles, either "weighted_average" or "min_max".
                    weighted_average: Average percentiles using effective dataset sample proportions.
                    min_max: Use the min of the 1st percentile and max of the 99th percentile.
        """

        self.tag = EmbodimentTag.NEW_EMBODIMENT.value
        self.merged_metadata: dict[str, DatasetMetadata] = {}
        # Group metadata by tag
        all_metadatas: dict[str, list[DatasetMetadata]] = {}
        for dataset in self.datasets:
            if dataset.tag not in all_metadatas:
                all_metadatas[dataset.tag] = []
            all_metadatas[dataset.tag].append(dataset.metadata)
        for tag, metadatas in all_metadatas.items():
            self.merged_metadata[tag] = self.merge_metadata(
                metadatas=metadatas,
                dataset_sample_proportions=self.dataset_sample_proportions.tolist(),
                percentile_mixing_method=metadata_config["percentile_mixing_method"],
            )
        for dataset in self.datasets:
            dataset.set_transforms_metadata(self.merged_metadata[dataset.tag])
