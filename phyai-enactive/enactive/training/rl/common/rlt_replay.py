"""One finalized episode per upstream RLinf trajectory; chunks remain samples."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import functional as F

if TYPE_CHECKING:
    from rlinf.data.schema.embodied_types import Trajectory


REPLAY_SEMANTICS = "confirmed_model_full_requests_v2"


def uses_executed_windows(replay_semantics: str | None) -> bool:
    """Only the executed-window contract masks unexecuted steps in the critic."""
    if replay_semantics == REPLAY_SEMANTICS:
        return False
    from enactive.training.rl.common.rlt_arx_replay import ARX_REPLAY_SEMANTICS

    if replay_semantics == ARX_REPLAY_SEMANTICS:
        return True
    raise ValueError(f"Unsupported RLT replay_semantics: {replay_semantics!r}")


def eligible_model_rows(rows: list[dict]) -> list[dict]:
    """Keep confirmed Actor/VLA transitions; exclude unknown or interrupted control."""
    return [row for row in rows if row.get("source") in {"actor", "vla"} and row.get("q_eligible") is True]


def eligible_replay_rows(rows: list[dict], contract: Mapping[str, Any], *, action_dim: int | None = None) -> list[dict]:
    """Use the same receipt and ending requirements for live ingestion and snapshot imports."""
    if not uses_executed_windows(contract.get("replay_semantics", REPLAY_SEMANTICS)):
        return eligible_model_rows(rows)
    from enactive.training.rl.common.rlt_arx_replay import eligible_arx_rows

    return eligible_arx_rows(
        rows, critic_action=contract["critic_action"], human_critic=contract.get("human_critic"),
        action_dim=contract["actor"]["action_dim"] if action_dim is None else action_dim,
    )


def replay_bound_observations(buffer):
    """Read every training-window observation without drawing or advancing RNG."""
    window = max(0, int(buffer.sample_window_size))
    identities = buffer._trajectory_id_list[-window:] if window else buffer._trajectory_id_list
    batches = []
    for identity in identities:
        cache = buffer._flat_trajectory_cache
        flat = cache.get(identity) if cache is not None else None
        if flat is None:
            weights = buffer._trajectory_index[identity]["model_weights_id"]
            flat = buffer._flatten_trajectory(buffer._load_trajectory(identity, weights))
        batches.append(
            {
                "obs": {k: flat["curr_obs"][k].detach().float().cpu() for k in ("z_rl", "proprio", "ref_chunk")},
                "valid_mask": flat["forward_inputs"]["valid_mask"].detach().bool().cpu(),
            }
        )
    if not batches:
        raise ValueError("Direction projection requires nonempty reliable replay observations")
    return {
        "obs": {k: torch.cat([b["obs"][k] for b in batches]).clone() for k in batches[0]["obs"]},
        "valid_mask": torch.cat([b["valid_mask"] for b in batches]).clone(),
    }


def episode_trajectory(
    rows: Sequence[Mapping[str, Any]],
    *,
    chunk_size: int,
    action_dim: int,
    policy_version: int | str,
    contract: Mapping[str, Any] | None = None,
) -> Trajectory:
    """Pack a finalized replay group using the persisted replay contract."""
    if contract is not None and uses_executed_windows(contract.get("replay_semantics")):
        from enactive.training.rl.common.rlt_arx_replay import arx_episode_trajectory

        return arx_episode_trajectory(
            rows,
            chunk_size=chunk_size,
            action_dim=action_dim,
            policy_version=policy_version,
            contract=contract,
        )

    from rlinf.data.schema.embodied_types import Trajectory

    if not rows:
        raise ValueError("Cannot train on an empty episode")
    tensors = {key: [] for key in ("actions", "rewards", "terminations", "dones", "truncations")}
    observations = {side: {k: [] for k in ("z_rl", "proprio", "ref_chunk")} for side in ("curr_obs", "next_obs")}
    extras = {
        k: []
        for k in (
            "valid_mask",
            "bootstrap",
            "requested_physical",
            "executed_physical",
            "robot_targets",
            "source_actor",
            "requested_chunk_normalized",
            "requested_chunk_physical",
            "feedback_after",
        )
    }
    for row in rows:
        count = int(row["valid_count"])
        if not 0 < count <= chunk_size:
            raise ValueError("Invalid execution count")

        def padded(value, count=count):
            value = torch.as_tensor(value, dtype=torch.float32).detach().cpu()
            if value.shape != (count, action_dim) or not torch.isfinite(value).all():
                raise ValueError("Invalid action receipt shape/values")
            return F.pad(value, (0, 0, 0, chunk_size - count))[None]

        # The request is the agent's action. Controller clipping is part of the environment.
        prefix = padded(row["requested_normalized"])[0, :count]
        requested = row.get("requested_chunk_normalized")
        if requested is None:
            if count != chunk_size:
                raise ValueError("Partial transition requires the complete requested normalized chunk")
            requested = row["requested_normalized"]
        requested = torch.as_tensor(requested, dtype=torch.float32).detach().cpu()
        if requested.shape != (chunk_size, action_dim) or not torch.isfinite(requested).all():
            raise ValueError("Invalid complete requested normalized chunk")
        if not torch.equal(requested[:count], prefix):
            raise ValueError("Complete requested chunk differs from confirmed request prefix")
        tensors["actions"].append(requested[None])
        reward = torch.as_tensor(row["rewards"], dtype=torch.float32)
        if reward.shape != (count,) or not torch.isfinite(reward).all():
            raise ValueError("Invalid reward receipt")
        tensors["rewards"].append(F.pad(reward, (0, chunk_size - count))[None])
        for key in ("terminations", "dones"):
            tensors[key].append(torch.tensor([[bool(row["terminated"])]]))
        tensors["truncations"].append(torch.tensor([[bool(row.get("truncated", False))]]))
        for side, name in (("curr_obs", "obs"), ("next_obs", "next_obs")):
            for key in observations[side]:
                observations[side][key].append(row[name][key].detach().cpu())
        extras["valid_mask"].append((torch.arange(chunk_size) < count)[None])
        extras["bootstrap"].append(torch.tensor([[bool(row["bootstrap"])]]))
        for key in ("requested_physical", "executed_physical", "robot_targets"):
            extras[key].append(padded(row[key]))
        extras["source_actor"].append(torch.tensor([[row["source"] == "actor"]]))
        for key, fallback in (
            ("requested_chunk_normalized", "requested_normalized"),
            ("requested_chunk_physical", "requested_physical"),
        ):
            value = torch.as_tensor(row.get(key, row[fallback]), dtype=torch.float32).detach().cpu()
            if value.shape == (count, action_dim):
                value = F.pad(value, (0, 0, 0, chunk_size - count))
            if value.shape != (chunk_size, action_dim) or not torch.isfinite(value).all():
                raise ValueError("Invalid complete requested action chunk")
            extras[key].append(requested[None] if key == "requested_chunk_normalized" else value[None])
        feedback = (
            torch.as_tensor(row.get("feedback_after", row["next_obs"]["proprio"][0]), dtype=torch.float32)
            .detach()
            .cpu()
        )
        extras["feedback_after"].append(feedback[None])
    return Trajectory(
        model_weights_id=str(policy_version),
        **{key: torch.stack(value) for key, value in tensors.items()},
        **{side: {key: torch.stack(value) for key, value in obs.items()} for side, obs in observations.items()},
        forward_inputs={key: torch.stack(value) for key, value in extras.items()},
    )
