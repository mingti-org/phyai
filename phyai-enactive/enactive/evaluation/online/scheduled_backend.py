"""Native episode and result contracts consumed by the shared scheduling loop."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from enactive.evaluation.online.evtbench_results import validate_evtbench
from enactive.evaluation.online.hm3d_results import validate_hm3d, validate_hm3d_collection
from enactive.evaluation.online.ovon_results import validate_ovon, validate_ovon_collection
from enactive.runtime.simulator.base import EpisodeSpec


def _tracking_identity(episode):
    return str(episode.scene_id), str(episode.extra["official_episode_id"])


def _tracking_task_identity(payload):
    return str(payload["scene_path"]), str(payload["episode_id"])


def _objectnav_identity(episode):
    return str(episode.scene_id), str(episode.episode_id), int(episode.extra["dataset_index"])


def _objectnav_task_identity(payload):
    return str(payload["scene_id"]), str(payload["episode_id"]), int(payload["dataset_index"])


def _collection_episode(payload):
    return EpisodeSpec(
        str(payload["episode_id"]), str(payload["instruction"]), str(payload["scene_id"]),
        {**payload, "artifact_id": f"train_{int(payload['dataset_index']):06d}",
         "task_type": "objectnav", "split": "train"},
    )


@dataclass(frozen=True)
class ScheduledBackendContract:
    episode_identity: Callable
    task_identity: Callable
    validate_result: Callable
    validate_collection: Callable
    collection_episode: Callable | None = None


def backend_contract(name: str) -> ScheduledBackendContract:
    # Select the native schema once; the scheduler does not interpret backend names.
    contracts = {
        "evtbench": ScheduledBackendContract(_tracking_identity, _tracking_task_identity,
                                              validate_evtbench, validate_evtbench),
        "hm3d": ScheduledBackendContract(_objectnav_identity, _objectnav_task_identity,
                                          validate_hm3d, validate_hm3d_collection, _collection_episode),
        "ovon": ScheduledBackendContract(_objectnav_identity, _objectnav_task_identity,
                                          validate_ovon, validate_ovon_collection, _collection_episode),
    }
    try:
        return contracts[name]
    except KeyError as exc:
        raise ValueError(f"no scheduled episode contract registered for {name!r}") from exc
