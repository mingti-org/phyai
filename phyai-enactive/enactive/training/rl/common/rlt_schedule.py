"""Episode update planning and synchronous RLT schedule contracts.

The episode policy follows Grus ``enactive/rl/common/rlt_warmup.py`` (blob
9e632db99a5f), ``rlt_readiness.py`` (91838823a775), ``rlt_schedule.py``
(e61535f3f12f), and ``enactive/rl/rlinf/rlt_workers.py`` (911031a58eee).
"""

from collections.abc import Mapping
from copy import deepcopy
import math
from typing import Any

from enactive.training.rl.common.source_config import source_mapping

CHUNK_WARMUP_SCHEMA = "replay_chunks_critic_updates_v1"
_COUNTERS = (
    "transitions_since_train",
    "episodes_since_train",
    "total_transitions_added",
    "total_episodes_added",
    "pending_update_budget",
)
_ANCHORS = ("_warmup_ready_total_transitions", "_warmup_ready_total_episodes")
_ACTOR_WEIGHT_FIELDS = (
    "warmup_bc_weight", "online_bc_weight", "warmup_q_weight", "online_q_weight",
)


def validate_critic_lr_schedule(algorithm: Mapping[str, Any]) -> dict[str, Any] | None:
    """Resolve optional Critic LR settings in completed Critic updates."""
    value = algorithm.get("critic_lr_schedule")
    if value is None:
        return None
    field = "algorithm.critic_lr_schedule"
    spec = source_mapping(
        value, field, keys=("type", "total_steps", "warmup_steps", "warmup_ratio", "min_lr", "min_lr_rate"),
    )
    kind = spec.get("type", "warmup_cosine")
    if kind == "constant":
        source_mapping(spec, field, keys=("type",))
        return {"type": kind}
    if kind != "warmup_cosine":
        raise ValueError(f"{field}.type must be constant or warmup_cosine")
    total = spec.get("total_steps", 20_000)
    if type(total) is not int or total < 1:
        raise ValueError(f"{field}.total_steps must be a positive integer")
    if "warmup_steps" in spec and "warmup_ratio" in spec:
        raise ValueError(f"{field} accepts one of warmup_steps or warmup_ratio")
    if "warmup_steps" in spec:
        warmup = spec["warmup_steps"]
        if type(warmup) is not int or not 0 <= warmup < total:
            raise ValueError(f"{field}.warmup_steps must be an integer in [0, total_steps)")
    else:
        ratio = spec.get("warmup_ratio", 0.05)
        if type(ratio) not in (int, float) or not 0 <= ratio < 1:
            raise ValueError(f"{field}.warmup_ratio must be in [0, 1)")
        warmup = min(total - 1, max(1, round(ratio * total))) if ratio else 0
    if "min_lr" in spec and "min_lr_rate" in spec:
        raise ValueError(f"{field} accepts one of min_lr or min_lr_rate")
    if "min_lr" in spec:
        minimum = spec["min_lr"]
        peak = float(algorithm.get("critic_lr", algorithm.get("lr", 3e-4)))
        if type(minimum) not in (int, float) or not math.isfinite(peak) or not 0 <= minimum <= peak:
            raise ValueError(f"{field}.min_lr must be in [0, critic_lr]")
        rate = minimum / peak if peak else 0.0
    else:
        rate = spec.get("min_lr_rate", 0.1)
        if type(rate) not in (int, float) or not 0 <= rate <= 1:
            raise ValueError(f"{field}.min_lr_rate must be in [0, 1]")
    return {"type": kind, "total_steps": total, "warmup_steps": warmup, "min_lr_rate": float(rate)}


def critic_lr_optim_fields(algorithm: Mapping[str, Any]) -> dict[str, Any]:
    """Translate the same Critic schedule for the online and offline optimizers."""
    schedule = validate_critic_lr_schedule(algorithm)
    if schedule is None or schedule["type"] == "constant":
        return {"lr_scheduler": "torch_constant"}
    return {
        "lr_scheduler": "ref_warmup_cosine",
        "total_training_steps": schedule["total_steps"],
        "lr_warmup_steps": schedule["warmup_steps"],
        "min_lr_rate": schedule["min_lr_rate"],
    }


def build_critic_lr_scheduler(optimizer, algorithm: Mapping[str, Any] | None = None, *, last_epoch: int = -1):
    """Build the Critic scheduler from the same pinned RLinf implementation."""
    from rlinf.hybrid_engines.fsdp.utils import get_lr_scheduler

    group = optimizer.param_groups[0]
    fields = critic_lr_optim_fields({**(algorithm or {}), "critic_lr": group.get("initial_lr", group["lr"])})
    return get_lr_scheduler(
        lr_scheduler=fields["lr_scheduler"],
        optimizer=optimizer,
        num_warmup_steps=fields.get("lr_warmup_steps", 0),
        num_training_steps=fields.get("total_training_steps", 0),
        min_lr_rate=fields.get("min_lr_rate"),
        last_epoch=last_epoch,
    )


def validate_actor_weight_schedule(
    algorithm: Mapping[str, Any], training: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Normalize the explicit episode Actor objective schedule."""
    field = "algorithm.actor_weight_schedule"
    if "actor_weight_schedule" not in algorithm:
        return None
    spec = source_mapping(
        algorithm["actor_weight_schedule"], field,
        keys=("enable", "update_unit", "warmup_updates", "ramp_updates", *_ACTOR_WEIGHT_FIELDS),
    )
    if spec.get("update_unit") != "critic_updates":
        raise ValueError(f"{field}.update_unit must be critic_updates")
    if {"online_ramp_updates", "online_q_warmup_updates"} & set(training or {}):
        raise ValueError(f"{field} conflicts with legacy online ramp/warmup updates")
    enabled = spec.get("enable", True)
    if type(enabled) is not bool:
        raise ValueError(f"{field}.enable must be a boolean")
    warmup, ramp = spec.get("warmup_updates", 0), spec.get("ramp_updates", 1)
    if type(warmup) is not int or warmup < 0 or type(ramp) is not int or ramp < 1:
        raise ValueError(f"{field} requires integer warmup_updates >= 0 and ramp_updates >= 1")
    base = {"bc_weight": algorithm.get("bc_weight", 5.0), "q_weight": algorithm.get("q_weight", 0.1)}
    weights = {}
    for name in _ACTOR_WEIGHT_FIELDS:
        weight = spec.get(name, base[name.partition("_")[2]])
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
            raise ValueError(f"{field}.{name} must be nonnegative and finite")
        weights[name] = float(weight)
    return {"enable": enabled, "update_unit": "critic_updates", "warmup_updates": warmup, "ramp_updates": ramp, **weights}


def resolve_actor_weight_schedule(
    algorithm: Mapping[str, Any], critic_updates: int, *, mode: str = "episode",
) -> dict[str, Any]:
    """Evaluate at the completed Critic update count, using normalized weights in RLinf mode."""
    if mode not in {"episode", "rlinf"}:
        raise ValueError("Actor weight schedule mode must be episode or rlinf")
    schedule = algorithm.get("actor_weight_schedule") if mode == "rlinf" else validate_actor_weight_schedule(algorithm)
    if schedule is None or not schedule["enable"]:
        return {
            "enable": False, "step": critic_updates, "progress": 1.0,
            "bc_weight": float(algorithm.get("bc_weight", 5.0)), "q_weight": float(algorithm.get("q_weight", 0.1)),
        }
    elapsed = critic_updates - schedule["warmup_updates"]
    ramp = schedule["ramp_updates"]
    if mode == "rlinf":
        if elapsed < 0:
            progress = 0.0
        else:
            progress = min(1.0, (elapsed + 1) / ramp) if ramp else 1.0
        weights = {
            f"{name}_weight": schedule[f"warmup_{name}_weight"]
            + progress * (schedule[f"online_{name}_weight"] - schedule[f"warmup_{name}_weight"])
            for name in ("bc", "q")
        }
        return {**schedule, **weights, "step": critic_updates, "progress": progress}
    progress = min(1.0, max(0.0, elapsed / ramp))
    weights = {
        f"{name}_weight": (1.0 - progress) * schedule[f"warmup_{name}_weight"] + progress * schedule[f"online_{name}_weight"]
        for name in ("bc", "q")
    }
    return {**schedule, **weights, "step": critic_updates, "progress": progress}


def validate_vla_warmup(training: Mapping[str, Any]) -> dict[str, Any] | None:
    """Normalize the optional episode warmup schema.

    Seeding counts trainable replay chunks. Actor execution eligibility counts
    completed Critic updates, independently of the optional post-collection
    update target, which defaults to zero.
    """
    value = training.get("vla_warmup")
    if value is None:
        return None
    field = "training.vla_warmup"
    minimums = {
        "min_replay_records": 1,
        "actor_enable_after_critic_updates": 1,
        "warmup_post_collect_updates": 0,
    }
    value = source_mapping(value, field, keys=("schema", *minimums))
    schema = value.get("schema")
    if type(schema) is not str or schema != CHUNK_WARMUP_SCHEMA:
        raise ValueError(f"{field}.schema must be {CHUNK_WARMUP_SCHEMA}")
    warmup = {"warmup_post_collect_updates": 0, **value}
    for key, minimum in minimums.items():
        count = warmup.get(key)
        if type(count) is not int or count < minimum:
            raise ValueError(f"{field}.{key} must be an integer >= {minimum}")
    return warmup


def validate_utd_ratio(training: Mapping[str, Any]) -> float | None:
    """Return the optional positive finite Critic-update limit per replay record."""
    value = training.get("utd_ratio")
    if value is None:
        return None
    message = "training.utd_ratio must be a finite positive number"
    if type(value) not in (int, float):
        raise ValueError(message)
    try:
        ratio = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError(message)
    return ratio


def episode_update_budget(
    *,
    wait_for_samples: bool,
    critic_updates: int,
    sampling_chunk_samples: int,
    update_epoch: int,
    critic_actor_ratio: int,
    vla_warmup: Mapping[str, Any] | None = None,
    utd_ratio: float | None = None,
    replay_seeded: bool = False,
) -> int:
    """Plan Critic updates for an episode using the Grus worker's budget.

    Pass validated config values and the restored total of completed Critic
    updates. ``wait_for_samples`` represents the native replay readiness gate.
    ``sampling_chunk_samples`` counts trainable records in the active sampling
    window before batch sampling.

    The caller latches and persists ``replay_seeded`` once the window meets
    ``min_replay_records``. A seeded window still needs at least one record.
    The post-collection target is cumulative. UTD rounds the total allowance
    down to the Critic:Actor cadence before subtracting completed updates.
    """
    if wait_for_samples:
        return 0
    planned = update_epoch
    if vla_warmup is not None:
        minimum = 1 if replay_seeded else vla_warmup["min_replay_records"]
        if sampling_chunk_samples < minimum:
            return 0
        planned = max(planned, vla_warmup["warmup_post_collect_updates"] - critic_updates)
    if utd_ratio is None:
        return planned
    cap = utd_ratio * sampling_chunk_samples
    if math.isinf(cap):
        return planned
    cap_updates = math.floor(cap)
    cap_updates -= cap_updates % critic_actor_ratio
    return min(planned, max(0, cap_updates - critic_updates))


def scheduled_source(cfg: Any, source: str, version: int) -> str:
    """Apply the original version gate only to requested actor control."""
    algorithm = _config_value(cfg, "algorithm", {})
    schedule = _config_value(algorithm, "rlt_schedule", {})
    if source != "actor" or not _config_value(schedule, "enable", False) or _config_value(
        _config_value(cfg, "runner", {}), "only_eval", False
    ):
        return source
    from rlinf.algorithms.rlt.route import SimulatorRLTRoute

    route = SimulatorRLTRoute(
        use_schedule=True,
        warmup_updates=int(_config_value(schedule, "warmup_post_collect_updates")),
    )
    return source if route._ready_for_online(version) else "vla"


def _config_value(config: Any, key: str, default: Any = None) -> Any:
    """Read a config field from dict-like and attribute-based config objects."""
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    value = getattr(config, key, default)
    return default if value is None else value


def schedule_enabled(cfg: Any) -> bool:
    """Return whether the persisted RLT source schedule is enabled."""
    algorithm = _config_value(cfg, "algorithm", {})
    schedule = _config_value(algorithm, "rlt_schedule", {})
    return bool(_config_value(schedule, "enable", False))


def schedule_state(worker: Any) -> dict[str, Any] | None:
    if not getattr(worker, "use_rlt_schedule", False):
        return None
    state = {key: getattr(worker, key) for key in (*_COUNTERS, *_ANCHORS)}
    state.update(
        version=1,
        last_replay_metrics=deepcopy(getattr(worker, "_last_replay_metrics", {})),
        last_schedule_metrics=deepcopy(getattr(worker, "last_schedule_metrics", {})),
    )
    validate_schedule_state(state, update_step=int(worker.update_step))
    return state


def validate_schedule_state(state: Any, *, update_step: int) -> None:
    if not isinstance(state, dict) or type(state.get("version")) is not int or state["version"] != 1:
        raise ValueError("RLinf schedule snapshot must contain versioned counters and ready anchors")
    if type(update_step) is not int or update_step < 0:
        raise ValueError("Invalid RLinf learner update count")
    for key in _COUNTERS:
        if type(state.get(key)) is not int or state[key] < 0:
            raise ValueError(f"Invalid RLinf schedule counter: {key}")
    for key in _ANCHORS:
        value = state.get(key)
        if key not in state or (value is not None and (type(value) is not int or value < 0)):
            raise ValueError(f"Invalid RLinf ready anchor: {key}")
    for recent, total, anchor in (
        ("transitions_since_train", "total_transitions_added", _ANCHORS[0]),
        ("episodes_since_train", "total_episodes_added", _ANCHORS[1]),
    ):
        if state[recent] > state[total] or (state[anchor] is not None and state[anchor] > state[total]):
            raise ValueError("RLinf schedule counters/anchors are inconsistent")
    if (state[_ANCHORS[0]] is None) != (state[_ANCHORS[1]] is None):
        raise ValueError("Both RLinf ready anchors must be present together")
    if update_step and state[_ANCHORS[0]] is None:
        raise ValueError("An updated RLinf learner requires its original ready anchors")
    for key in ("last_replay_metrics", "last_schedule_metrics"):
        if not isinstance(state.get(key), dict):
            raise ValueError(f"Missing RLinf schedule diagnostics: {key}")


def restore_schedule_state(worker: Any, state: dict[str, Any] | None) -> None:
    if not getattr(worker, "use_rlt_schedule", False):
        if state is not None:
            raise ValueError("Cannot restore an RLinf schedule into episode training")
        return
    validate_schedule_state(state, update_step=worker.update_step)
    for key in (*_COUNTERS, *_ANCHORS):
        setattr(worker, key, state[key])
    worker._last_replay_metrics = deepcopy(state["last_replay_metrics"])
    worker.last_schedule_metrics = deepcopy(state["last_schedule_metrics"])
