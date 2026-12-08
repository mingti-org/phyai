"""Materialize confirmed ARX execution windows for the shared RLinf replay buffer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import functional as F

from enactive.modeling.models.common.rlt_action import RLTActionEncoding
from enactive.training.rl.backends.base import MEASURED_CRITIC_ACTION

if TYPE_CHECKING:
    from rlinf.data.schema.embodied_types import Trajectory


ARX_REPLAY_SEMANTICS = "confirmed_robot_executed_windows_v1"
EXECUTED_CRITIC_ACTION = "executed_normalized"


def _validate_critic_action(value: Any) -> str:
    if value not in (EXECUTED_CRITIC_ACTION, MEASURED_CRITIC_ACTION):
        raise ValueError("ARX replay requires an explicit executed or measured critic_action")
    return value


def validate_arx_replay_contract(contract: Mapping[str, Any]) -> str:
    """Return the Critic action mode from a current or persisted ARX contract."""
    if not isinstance(contract, Mapping) or contract.get("replay_semantics") != ARX_REPLAY_SEMANTICS:
        raise ValueError(f"ARX replay requires replay_semantics={ARX_REPLAY_SEMANTICS}")
    return _validate_critic_action(contract.get("critic_action"))


def _confirmed_model_row(row: Mapping[str, Any]) -> bool:
    result_id = row.get("result_id")
    return (
        row.get("source") in ("actor", "vla")
        and row.get("q_eligible") is True
        and isinstance(result_id, str)
        and bool(result_id)
        and row.get("handover") is None
        and row.get("actor_preview") is not True
    )


def eligible_arx_rows(
    rows: Sequence[dict[str, Any]], *, critic_action: str, action_dim: int, human_critic: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Select confirmed windows and retain the binding to the ending window."""
    confirmed = [
        row for row in rows
        if _confirmed_model_row(row) or (human_critic and _confirmed_human_row(row, human_critic))
    ]
    if _validate_critic_action(critic_action) == EXECUTED_CRITIC_ACTION:
        return confirmed
    selected = []
    for row in confirmed:
        try:
            _finite_tensor(
                row.get("measured_qpos_after_steps"),
                "measured_qpos_after_steps",
                (row["valid_count"], action_dim),
            )
        except ValueError:
            continue
        selected.append(row)
    return selected if selected and selected[-1] is rows[-1] else []


def _confirmed_human_row(row: Mapping[str, Any], contract: Mapping[str, Any]) -> bool:
    from enactive.training.rl.common.rlt_arx_human import HUMAN_REPLAY_SCHEMA

    evidence = row.get("human_evidence")
    return (
        row.get("source") == "human"
        and row.get("q_eligible") is True
        and isinstance(row.get("result_id"), str)
        and bool(row["result_id"])
        and isinstance(evidence, Mapping)
        and contract.get("schema") == evidence.get("schema") == HUMAN_REPLAY_SCHEMA
        and evidence.get("action_semantics") == contract.get("action_semantics")
        and type(row.get("human_bc_eligible")) is bool
    )


def _finite_tensor(value: Any, field: str, shape: tuple[int, ...] | None = None) -> torch.Tensor:
    try:
        tensor = torch.as_tensor(value, dtype=torch.float32, device="cpu").detach()
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError(f"Missing or invalid ARX {field}") from error
    if (shape is not None and tensor.shape != shape) or not torch.isfinite(tensor).all():
        raise ValueError(f"Invalid ARX {field} shape/values")
    return tensor


def measured_step_positions(
    receipts: Sequence[Mapping[str, Any]], count: int, *, action_dim: int
) -> torch.Tensor | None:
    """Read one fresh robot pose from each single-step receipt, or return no measurement."""
    if not count or len(receipts) != count:
        return None
    positions = []
    for receipt in receipts:
        trace = receipt.get("feedback_trace")
        if receipt.get("executed_steps") != 1 or not isinstance(trace, (list, tuple)) or not trace:
            return None
        feedback = trace[-1]
        if not isinstance(feedback, Mapping) or feedback.get("target_index") != 1:
            return None
        start, end = receipt.get("started_at"), receipt.get("completed_at")
        timestamps = feedback.get("timestamps")
        if not isinstance(timestamps, Mapping):
            return None
        stamps = (start, end, timestamps.get("left"), timestamps.get("right"))
        if any(type(stamp) not in (float, int) or not math.isfinite(stamp) for stamp in stamps):
            return None
        if any(not start < stamp <= end or end - stamp > 0.5 for stamp in stamps[2:]):
            return None
        try:
            positions.append(_finite_tensor(feedback.get("positions"), "step feedback", (action_dim,)))
        except ValueError:
            return None
    return torch.stack(positions)


def _observation(row: Mapping[str, Any], name: str, chunk_size: int, action_dim: int) -> dict[str, torch.Tensor]:
    obs = row.get(name)
    if not isinstance(obs, Mapping):
        raise ValueError(f"Missing ARX {name} features")
    z_rl = _finite_tensor(obs.get("z_rl"), f"{name}.z_rl")
    proprio = _finite_tensor(obs.get("proprio"), f"{name}.proprio", (1, action_dim))
    reference = _finite_tensor(obs.get("ref_chunk"), f"{name}.ref_chunk")
    if z_rl.ndim != 2 or z_rl.shape[0] != 1 or z_rl.shape[1] == 0:
        raise ValueError(f"Invalid ARX {name}.z_rl feature shape")
    if (
        reference.ndim != 3
        or reference.shape[0] != 1
        or reference.shape[1] < chunk_size
        or reference.shape[2] != action_dim
    ):
        raise ValueError(f"Invalid ARX {name}.ref_chunk feature shape")
    return {"z_rl": z_rl, "proprio": proprio, "ref_chunk": reference}


def _ending_flags(row: Mapping[str, Any]) -> tuple[bool, bool, bool]:
    terminated, truncated, bootstrap = (row.get(key) for key in ("terminated", "truncated", "bootstrap"))
    if not all(type(flag) is bool for flag in (terminated, truncated, bootstrap)):
        raise ValueError("ARX replay requires explicit finalized termination, truncation and bootstrap flags")
    if terminated and (truncated or bootstrap):
        raise ValueError("Inconsistent ARX ending flags")
    if terminated or truncated:
        ending = row.get("end_result")
        if (
            not isinstance(ending, Mapping)
            or ending.get("status") != "observed"
            or ending.get("source", row["source"]) != row["source"]
        ):
            raise ValueError("ARX replay ending requires paired journal evidence")
        result_id = ending.get("result_id")
        if result_id != row["result_id"]:
            raise ValueError("ARX ending does not match the execution receipt")
    return terminated, truncated, bootstrap


def _requested_chunk(
    row: Mapping[str, Any], kind: str, count: int, chunk_size: int, action_dim: int
) -> torch.Tensor:
    name = f"requested_{kind}"
    prefix = _finite_tensor(row.get(name), name, (count, action_dim))
    chunk_name = f"requested_chunk_{kind}"
    chunk = _finite_tensor(row.get(chunk_name, prefix), chunk_name)
    if (
        chunk.ndim != 2
        or chunk.shape[1] != action_dim
        or not count <= chunk.shape[0] <= chunk_size
        or not torch.equal(chunk[:count], prefix)
    ):
        raise ValueError(f"ARX {chunk_name} does not match its confirmed request prefix")
    return chunk


def arx_episode_trajectory(
    rows: Sequence[Mapping[str, Any]],
    *,
    chunk_size: int,
    action_dim: int,
    policy_version: int | str,
    contract: Mapping[str, Any],
) -> Trajectory:
    """Pack finalized receipt windows, with zero padding outside the valid prefix.

    Requests and ref_chunk are in policy source coordinates. robot_targets and
    measured_qpos_after_steps are in robot coordinates. The journal owns ending
    validation and supplies next_obs, rewards and ending flags.
    """
    from rlinf.data.schema.embodied_types import Trajectory

    critic_action = validate_arx_replay_contract(contract)
    actor = contract.get("actor")
    if (
        not isinstance(actor, Mapping)
        or actor.get("chunk_size") != chunk_size
        or actor.get("action_dim") != action_dim
    ):
        raise ValueError("ARX replay dimensions must match the persisted actor contract")
    encoding = RLTActionEncoding(action_dim, actor.get("action_encoding"))
    if not rows:
        raise ValueError("Cannot train on an empty ARX episode")
    human_contract = contract.get("human_critic")
    tensors = {key: [] for key in ("actions", "rewards", "terminations", "truncations", "dones")}
    if human_contract is not None:
        tensors["intervene_flags"] = []
    observations = {side: [] for side in ("curr_obs", "next_obs")}
    forward_inputs = []
    steps = torch.arange(chunk_size)

    def pad(value: torch.Tensor) -> torch.Tensor:
        return F.pad(value, (0, 0, 0, chunk_size - value.shape[0]))[None]

    for row in rows:
        human = row.get("source") == "human"
        if human and human_contract is not None:
            if not _confirmed_human_row(row, human_contract):
                raise ValueError("ARX human replay requires a verified independent capture window")
        elif not _confirmed_model_row(row):
            raise ValueError("ARX replay requires a confirmed Actor/VLA execution receipt")
        count = row.get("valid_count")
        if type(count) is not int or not 0 < count <= chunk_size:
            raise ValueError("Invalid ARX execution count")
        shape = (count, action_dim)
        obs = _observation(row, "obs", chunk_size, action_dim)
        next_obs = _observation(row, "next_obs", chunk_size, action_dim)
        if any(obs[key].shape != next_obs[key].shape for key in obs):
            raise ValueError("ARX next observation shape differs from the current observation")
        terminated, truncated, bootstrap = _ending_flags(row)
        rewards = _finite_tensor(row.get("rewards"), "rewards", (count,))
        feedback_after = _finite_tensor(row.get("feedback_after"), "feedback_after", (action_dim,))
        proprio = obs["proprio"]
        if human:
            # Kinesthetic positions are an action proxy. Model request/command fields
            # have an empty audit mask, and Trajectory still has homogeneous keys.
            requested_normalized = requested_physical = executed = robot_targets = torch.empty((0, action_dim))
            measured = _finite_tensor(row.get("measured_qpos_after_steps"), "measured_qpos_after_steps", shape)
            critic = encoding.encode_robot(measured[None], proprio)[0]
            actor_bc = _finite_tensor(row.get("actor_bc_robot"), "actor_bc_robot", shape)
            bc = encoding.encode_robot(actor_bc[None], proprio)[0]
            if encoding.output_activation == "tanh" and not bool(
                (critic.abs() <= 1 + 1e-6).all() and (bc.abs() <= 1 + 1e-6).all()
            ):
                raise ValueError("ARX human replay action exceeds the calibrated representation")
        else:
            requested_normalized = _requested_chunk(row, "normalized", count, chunk_size, action_dim)
            requested_physical = _requested_chunk(row, "physical", count, chunk_size, action_dim)
            if requested_normalized.shape != requested_physical.shape:
                raise ValueError("ARX normalized and physical request lengths differ")
            executed = _finite_tensor(row.get("executed_physical"), "executed_physical", shape)
            robot_targets = _finite_tensor(row.get("robot_targets"), "robot_targets", shape)
            critic = bc = encoding.encode_robot(robot_targets[None], proprio)[0]
            if critic_action == MEASURED_CRITIC_ACTION:
                measured = _finite_tensor(row.get("measured_qpos_after_steps"), "measured_qpos_after_steps", shape)
                critic = encoding.encode_robot(measured[None], proprio)[0]
        if not torch.isfinite(critic).all() or (human_contract is not None and not torch.isfinite(bc).all()):
            raise ValueError("ARX action encoding produced non-finite labels")

        valid = steps < count
        tensors["actions"].append(pad(critic))
        tensors["rewards"].append(F.pad(rewards, (0, chunk_size - count))[None])
        tensors["terminations"].append(torch.tensor([[terminated]]))
        tensors["truncations"].append(torch.tensor([[truncated]]))
        tensors["dones"].append(torch.tensor([[terminated or truncated]]))
        observations["curr_obs"].append(obs)
        observations["next_obs"].append(next_obs)
        forward_inputs.append({
            "valid_mask": valid[None],
            "bootstrap": torch.tensor([[bootstrap]]),
            "source_actor": torch.tensor([[row["source"] == "actor"]]),
            "requested_physical": pad(requested_physical[:count]),
            "executed_physical": pad(executed),
            "robot_targets": pad(robot_targets),
            "requested_chunk_normalized": pad(requested_normalized),
            "requested_chunk_physical": pad(requested_physical),
            "requested_chunk_mask": (steps < len(requested_normalized))[None],
            "feedback_after": feedback_after[None],
        })
        if human_contract is not None:
            flags = valid & (human and row["human_bc_eligible"])
            tensors["intervene_flags"].append(flags[:, None].expand(-1, action_dim).reshape(1, -1))
            forward_inputs[-1].update(actor_bc_normalized=pad(bc), source_human=torch.tensor([[human]]))

    return Trajectory(
        model_weights_id=str(policy_version),
        **{key: torch.stack(value) for key, value in tensors.items()},
        **{
            side: {key: torch.stack([obs[key] for obs in batch]) for key in batch[0]}
            for side, batch in observations.items()
        },
        forward_inputs={key: torch.stack([inputs[key] for inputs in forward_inputs]) for key in forward_inputs[0]},
    )
