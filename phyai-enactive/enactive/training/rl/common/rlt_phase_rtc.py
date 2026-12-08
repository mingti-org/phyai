"""Phased training-prefix RTC on the ordinary episode worker."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import torch

from enactive.core.common.action_chunking import RTC_STRATEGY_TRAINED_PREFIX, resolve_rtc_overlap_window


INSERTION_SCOPE = "insertion_v1"
PHASE_ACTIONS = ("stage2_start", "stage2_end", "stage2_success", "stage2_failure")


class RTCPrefixSuperseded(ValueError):
    """The environment explicitly rejected a prefix commitment at a control boundary."""


def phase_replay_options(training: dict, mode: str, *, checkpoint: Path, chunk: int, horizon: int) -> dict | None:
    """Resolve the opt-in episode contract from H800 checkpoint metadata."""
    scope = training.get("replay_scope", "episode")
    stride = training.get("replay_stride", 1)
    if scope not in ("episode", INSERTION_SCOPE) or mode not in ("off", "training_prefix"):
        raise ValueError("Invalid RLT replay_scope or vla_rtc_mode")
    if type(stride) is not int or not 1 <= stride <= chunk:
        raise ValueError("training.replay_stride must be an integer within the execution horizon")
    if scope != INSERTION_SCOPE:
        if stride != 1 or mode != "off":
            raise ValueError("Training-prefix RTC and overlapping replay require training.replay_scope=insertion_v1")
        return None
    if training.get("schedule", "episode") != "episode":
        raise ValueError("Insertion replay requires the episode training schedule")
    delay = 0
    if mode == "training_prefix":
        config = json.loads((checkpoint / "config.json").read_text())
        generator = config.get("dit_config", {}).get("generator_cfg", {})
        trained = generator.get("rtc_training_max_delay_steps", 0)
        if type(trained) is not int or not 0 < trained < horizon:
            raise ValueError("Training-prefix RTC requires a checkpoint with rtc_training_max_delay_steps")
        if generator.get("action_horizon", horizon) != horizon:
            raise ValueError("Training-prefix RTC checkpoint action horizons differ")
        _, delay = resolve_rtc_overlap_window(action_horizon=horizon, execute_horizon=chunk, trained_delay=trained)
    return {"schema": "arx_phased_replay_v1", "replay_scope": scope, "replay_stride": stride,
            "vla_rtc_mode": mode, "rtc_delay": delay}


def require_executor_phase_capabilities(health: dict, config: dict | None) -> None:
    if config is None:
        return
    capabilities = ["segment_end_supported"]
    if config["rtc_delay"]:
        capabilities.append("committed_prefix_supported")
    if config["replay_stride"] > 1:
        capabilities.append("stride_observations_supported")
    missing = [key for key in capabilities if health.get(key) is not True]
    if missing:
        raise ValueError(f"ARX phased replay requires executor capabilities {', '.join(missing)}")


def infer_trained_prefix(model, raw: dict, prefix: np.ndarray | None, *, device, horizon: int, action_dim: int):
    """Return the full canonical robot-frame prediction through existing model hooks."""
    proprio = raw["proprio_state"]
    inputs = model.build_policy_inputs(
        instruction=raw["instruction"], rgb_views=raw["rgb_views"], proprio_state=proprio, device=device,
    )
    if prefix is not None:
        inputs.update(
            action_prefix=model.encode_policy_action_prefix(prefix, proprio_state=proprio, device=device),
            action_prefix_length=len(prefix),
            action_prefix_strategy=RTC_STRATEGY_TRAINED_PREFIX,
        )
    output = model.infer_policy(inputs)
    actions = np.asarray(model.decode_policy_actions(output, proprio_state=proprio), dtype=np.float32)
    if actions.shape != (horizon, action_dim) or not np.isfinite(actions).all():
        raise ValueError("Training-prefix RTC prediction differs from the checkpoint action contract")
    return actions


def _completed(receipt: dict, count: int) -> bool:
    return (
        len(receipt["actions"]) == count and receipt.get("q_eligible") is True
        and not any(receipt.get(key) for key in ("terminated", "truncated", "handover"))
    )


async def rtc_cycle(raw, previous, *, chunk: int, delay: int, infer, commit, execute, cancelled):
    """Overlap one committed old prefix with a prediction, then execute its new suffix."""
    parts = []
    if cancelled():
        return raw, None, parts
    skip = 0
    if previous is None:
        predicted = await infer(raw, None)
    else:
        commit_id, prefix = await commit(previous[chunk:chunk + delay])
        if cancelled():
            return raw, None, parts
        prediction = asyncio.create_task(infer(raw, prefix))
        try:
            receipt = await execute(prefix, commit_id)
            parts.append((prefix, receipt))
        finally:
            # Join the reply even when the physical request fails so a late
            # prediction cannot enter the next phase's request/reply stream.
            reply, = await asyncio.gather(prediction, return_exceptions=True)
        raw = receipt["observation"]
        count = len(receipt["actions"])
        if count and not np.array_equal(receipt["robot_targets"], prefix[:count]):
            raise ValueError("Executed RTC prefix differs from the targets supplied to inference")
        if cancelled() or not _completed(receipt, delay):
            return raw, None, parts
        if isinstance(reply, BaseException):
            raise reply
        predicted, skip = reply, delay
    if cancelled():
        return raw, None, parts
    suffix = predicted[skip:chunk]
    receipt = await execute(suffix, None)
    parts.append((suffix, receipt))
    raw = receipt["observation"]
    retained = predicted if not cancelled() and _completed(receipt, len(suffix)) else None
    return raw, retained, parts


def rtc_execution_row(parts: list, *, chunk: int) -> dict | None:
    """Assemble confirmed targets across the old prefix and new suffix."""
    confirmed = [(request, receipt) for request, receipt in parts if len(receipt["actions"])]
    if not confirmed:
        return None
    last = confirmed[-1][1]
    authority = last["execution_authority"]
    ids = [receipt["result_id"] for _, receipt in confirmed]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("RTC cycle has missing or repeated execution receipt identities")
    for request, receipt in confirmed:
        if len(receipt["actions"]) > len(request) or receipt["execution_authority"] != authority:
            raise ValueError("RTC cycle crosses execution authority or exceeds its submitted actions")
    requested = np.concatenate([request[:len(receipt["actions"])] for request, receipt in confirmed])
    executed = np.concatenate([receipt["actions"] for _, receipt in confirmed])
    targets = np.concatenate([receipt["robot_targets"] for _, receipt in confirmed])
    if not 0 < len(executed) <= chunk or not requested.shape == executed.shape == targets.shape:
        raise ValueError("RTC cycle exceeds its confirmed execution window")
    if not all(np.isfinite(value).all() for value in (requested, executed, targets)):
        raise ValueError("RTC cycle has non-finite actions")
    measured = [receipt.get("measured_qpos_after_steps") for _, receipt in confirmed]
    return {
        "requested_physical": requested,
        "requested_chunk_physical": requested,
        "executed_physical": executed,
        "robot_targets": targets,
        "feedback_after": last["observation"]["proprio_state"],
        "valid_count": len(executed),
        "source": "vla",
        "coverage": {},
        "result_id": ids[-1],
        "receipt_ids": ids,
        "execution_authority": authority,
        "q_eligible": all(receipt.get("q_eligible") is True for _, receipt in confirmed)
        and not any(receipt.get("handover") for _, receipt in parts),
        "truncated": len(executed) < chunk or bool(last.get("truncated")),
        "measured_qpos_after_steps": np.concatenate(measured) if all(value is not None for value in measured) else None,
    }


def with_rtc_features(row: dict, obs: dict, next_obs: dict, encoding) -> dict:
    normalized = encoding.encode(torch.as_tensor(row["requested_physical"])[None], obs["proprio"])[0]
    return {**row, "obs": obs, "next_obs": next_obs, "requested_normalized": normalized,
            "requested_chunk_normalized": normalized}
