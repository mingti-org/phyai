"""Receipt-backed overlap windows within one confirmed insertion run."""

from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from enactive.training.rl.common.rlt_journal import atomic_torch_save
from enactive.training.rl.common.rlt_phase_rtc import with_rtc_features


_SCHEMA = "arx_stride_observations_v1"
_FEATURES = "stride_features.pt"


def stride_observations(parts: list, *, offset: int, stride: int, chunk: int) -> dict:
    """Join real intermediate observations, including the boundary between RTC parts."""
    count = sum(len(receipt["actions"]) for _, receipt in parts)
    cursor, samples = 0, {}
    for _, receipt in parts:
        for item in receipt.get("stride_observations", ()):
            samples[cursor + item["step"]] = item["observation"]
        cursor += len(receipt["actions"])
        if 0 < cursor < count and (offset + cursor) % stride in {0, chunk % stride}:
            samples[cursor] = receipt["observation"]
    return samples


class DeferredInsertionFeatures:
    """Bound raw observation writes and materialize only at a quiescent boundary."""

    def __init__(self, directory: Path, *, stride: int):
        self.directory, self.stride = directory, stride
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arx-insertion")
        self._pending = deque()
        self._paths = []

    def record(self, index: int, *, samples: dict, cycle: tuple | None = None) -> None:
        while self._pending and self._pending[0].done():
            self._pending.popleft().result()
        if len(self._pending) >= 8:
            raise RuntimeError("Insertion observation writer fell behind execution")
        if not samples and cycle is None:
            return
        path = self.directory / f"insertion-raw-{index:06d}.pt"
        self._paths.append((index, path))
        self._pending.append(self._pool.submit(atomic_torch_save, {"samples": samples, "cycle": cycle}, path))

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    async def materialize(self, journal, identity: str, infer, encoding) -> dict | None:
        await asyncio.to_thread(self.close)
        for pending in self._pending:
            pending.result()
        observations, last, before = {}, None, None
        for index, path in self._paths:
            payload = await asyncio.to_thread(torch.load, path, map_location="cpu", weights_only=False)
            cycle = payload["cycle"]
            if cycle is not None:
                row, raw, next_raw = cycle
                boundary = (row["start_step"], raw["control_generation"])
                obs = before[1] if before is not None and before[0] == boundary else await infer(raw)
                next_obs = await infer(next_raw)
                before = ((row["start_step"] + row["valid_count"], next_raw["control_generation"]), next_obs)
                row = with_rtc_features(row, obs, next_obs, encoding)
                journal.append(identity, index, row)
                last = row
            if payload["samples"]:
                observations[index] = {step: await infer(raw) for step, raw in payload["samples"].items()}
        if self.stride > 1:
            atomic_torch_save(
                {"schema": _SCHEMA, "stride": self.stride, "observations": observations}, self.directory / _FEATURES,
            )
        return last


def _contiguous(left: dict, right: dict) -> bool:
    return (
        left["journal_index"] + 1 == right["journal_index"]
        and left["start_step"] + left["valid_count"] == right["start_step"]
        and not any(left.get(key) for key in ("terminated", "truncated", "execution_truncated"))
        and left["execution_authority"] == right["execution_authority"]
        and left["source"] == right["source"]
        and left.get("handover") is None and right.get("handover") is None
        and left.get("phase_epoch") == right.get("phase_epoch")
        and left["stage2_segment_id"] == right["stage2_segment_id"]
    )


def _augment_run(run: list[dict], observations: dict, *, stride: int, chunk: int, encoding) -> list[dict]:
    step = 0
    bounds = {}
    steps = []
    originals = {}
    for row in run:
        originals[step] = row["valid_count"]
        bounds[step] = row["obs"]
        for offset, obs in observations.get(row["journal_index"], {}).items():
            if type(offset) is not int or not 0 < offset < row["valid_count"]:
                raise ValueError("Stride observation falls outside its confirmed receipt")
            bounds[step + offset] = obs
        steps.extend([row] * row["valid_count"])
        step += row["valid_count"]
        bounds[step] = row["next_obs"]
    columns = {
        key: torch.cat([torch.as_tensor(row[key]) for row in run])
        for key in ("requested_physical", "executed_physical", "robot_targets")
    }
    measured = [row.get("measured_qpos_after_steps") for row in run]
    if all(value is not None for value in measured):
        columns["measured_qpos_after_steps"] = torch.cat([torch.as_tensor(value) for value in measured])

    augmented = []
    for start in sorted(bounds):
        if (run[0]["stride_offset"] + start) % stride:
            continue
        end = min(start + chunk, len(steps))
        if end <= start or end not in bounds or originals.get(start) == end - start:
            continue
        first, last = steps[start], steps[end - 1]
        terminal = end == len(steps) and last["terminated"]
        if end - start < chunk and not terminal:
            continue
        obs, next_obs = bounds[start], bounds[end]
        requested = columns["requested_physical"][start:end]
        normalized = encoding.encode(requested[None], obs["proprio"])[0]
        rewards = torch.zeros(end - start)
        if terminal:
            rewards[-1] = last["rewards"][-1]
        augmented.append({
            **{key: value[start:end] for key, value in columns.items()},
            "requested_chunk_physical": requested,
            "requested_normalized": normalized,
            "requested_chunk_normalized": normalized,
            "obs": obs,
            "next_obs": next_obs,
            "feedback_after": next_obs["proprio"][0],
            "valid_count": end - start,
            "rewards": rewards,
            "terminated": terminal,
            "truncated": False,
            "bootstrap": not terminal,
            "source": first["source"],
            "q_eligible": True,
            "result_id": last["result_id"],
            "execution_authority": last["execution_authority"],
            "stage2_segment_id": first["stage2_segment_id"],
            "phase_epoch": first["phase_epoch"],
            "start_step": run[0]["start_step"] + start,
            "stride_offset": run[0]["stride_offset"] + start,
            **({"end_result": last["end_result"]} if terminal else {}),
        })
    return augmented


def expand_stride_rows(rows: list[dict], directory: Path, *, stride: int, chunk: int, encoding) -> list[dict]:
    """Add real stride windows to the finalized base receipts in the learner."""
    if stride <= 1 or not any(row.get("source") != "human" for row in rows):
        return rows
    payload = torch.load(directory / _FEATURES, map_location="cpu", weights_only=False)
    if payload.get("schema") != _SCHEMA or payload.get("stride") != stride:
        raise ValueError("Stride features differ from the finalized replay contract")
    augmented, run = [], []
    for row in rows:
        is_human = row.get("source") == "human"
        if run and (is_human or not _contiguous(run[-1], row)):
            augmented.extend(_augment_run(run, payload["observations"], stride=stride, chunk=chunk, encoding=encoding))
            run = []
        if not is_human:
            run.append(row)
    if run:
        augmented.extend(_augment_run(run, payload["observations"], stride=stride, chunk=chunk, encoding=encoding))
    return [*rows, *augmented]
