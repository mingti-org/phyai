"""Validation helpers for Enactive-owned RL source recipes."""

from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import urlsplit


def source_mapping(value: Any, path: str, *, keys: Iterable[str] | None = None) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{path} must be a mapping with string keys")
    if keys is not None:
        unknown = sorted(set(value).difference(keys))
        if unknown:
            raise ValueError(f"Unknown RL config fields: {', '.join(f'{path}.{key}' if path else key for key in unknown)}")
    return value


def reject_retired_fields(value: Mapping[str, Any], path: str, fields: Mapping[str, str]) -> None:
    for key, migration in fields.items():
        if key in value:
            raise ValueError(f"{path}.{key} is retired. {migration}")


def resolve_rollout_epoch(
    algorithm: Mapping[str, Any], *, target_rollouts: int, slots: int, slot_source: str
) -> int:
    if "rollout_epoch" in algorithm:
        if str(algorithm["name"]).strip().lower() != "ppo":
            raise ValueError("algorithm.rollout_epoch is derived for GRPO. Remove it from the source recipe.")
        epoch = algorithm["rollout_epoch"]
        if type(epoch) is not int or epoch <= 0:
            raise ValueError("PPO algorithm.rollout_epoch must be a positive integer")
        return epoch
    if target_rollouts % slots:
        raise ValueError(f"algorithm.group_size * data.rollout_batch_size must be divisible by {slot_source}")
    return target_rollouts // slots


def validate_worker_fields(workers: Any, *, keys: Iterable[str]) -> None:
    if not isinstance(workers, list):
        raise ValueError("workers must be a list of worker mappings")
    for index, worker in enumerate(workers):
        path = f"workers[{index}]"
        row = source_mapping(worker, path, keys=keys)
        url = urlsplit(str(row.get("url", "")))
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError(f"{path}.url must be an HTTP(S) URL with a host")
        port = row.get("service_port", url.port)
        if port is not None and (type(port) is not int or not 1 <= port <= 65535):
            raise ValueError(f"{path}.service_port must be an integer in [1, 65535]")
        slots = row.get("slots_per_worker", 1)
        if type(slots) is not int or slots <= 0:
            raise ValueError(f"{path}.slots_per_worker must be a positive integer")


def validate_video_fields(env: Mapping[str, Any]) -> None:
    for key in ("video_cfg", "eval_video_cfg"):
        path = f"env.{key}"
        value = source_mapping(env.get(key, {}), path)
        reject_retired_fields(value, path, {
            "video_base_dir": "The video directory is generated from training.output_dir.",
            "info_on_video": "The Enactive Habitat and UE recorders do not consume this overlay option.",
        })
        source_mapping(value, path, keys=("save_video", "fps"))
        if type(value.get("save_video", False)) is not bool:
            raise ValueError(f"{path}.save_video must be a boolean")
        fps = value.get("fps", 10)
        if type(fps) is not int or fps <= 0:
            raise ValueError(f"{path}.fps must be a positive integer")
