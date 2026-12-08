"""Learning acceptance needs a real matched baseline, completed schedule and rewards."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.ci.pi05_rlt_upstream import assess, online_config
from tools.ci.test_pi05_rlt_e2e_behavior import _evaluation


def test_q_ablation_cannot_leave_scheduled_q_contribution_enabled():
    from enactive.training.rl.algorithms.rlt_config import validate_rlinf_schedule

    args = SimpleNamespace(libero_root=Path("/sdk"), libero_python=Path("/python"), online_episodes=5000)
    full = online_config(Path("/feature"), args)
    validate_rlinf_schedule(full["training"], full["algorithm"])
    control = online_config(Path("/feature"), args, bc_only=True)
    assert control["algorithm"]["q_weight"] == 0
    for field in ("warmup_q_weight", "online_q_weight"):
        assert control["algorithm"]["actor_weight_schedule"][field] == 0
        control["algorithm"]["actor_weight_schedule"][field] = full["algorithm"]["actor_weight_schedule"][field]
    control["algorithm"]["q_weight"] = full["algorithm"]["q_weight"]
    assert control == full
    assert "actor_init_dir" not in full["training"]
    assert "updates_per_episode" not in full["training"]
    assert full["env"]["mujoco"]["num_episodes"] == 40
    assert full["env"]["mujoco"]["repeat_episodes"] is True


def _case():
    evaluations = {
        "teacher": _evaluation(1.0, (False, False)),
        "bc_only": _evaluation(1.0, (False, False)),
        "trained": _evaluation(1.0, (True, True)),
    }
    evidence = {
        name: {
            "schedule_complete": True,
            "actual_weight_schedule_checked": True,
            "positive_consumed_before_q_actor": True,
            "zero_consumed": True,
            "training_episode_ids": ["train-0"],
        }
        for name in ("trained", "bc_only")
    }
    return evaluations, evidence


@pytest.mark.parametrize("failure", ["warmup", "weights", "reward", "heldout", "bc_control"])
def test_apparent_improvement_cannot_hide_invalid_training_or_control(failure):
    evaluations, evidence = _case()
    assert assess(evaluations, evidence)["task_learning"]["proven"]
    if failure == "warmup":
        evidence["trained"]["schedule_complete"] = False
    elif failure == "weights":
        evidence["trained"]["actual_weight_schedule_checked"] = False
    elif failure == "reward":
        evidence["trained"]["positive_consumed_before_q_actor"] = False
    elif failure == "heldout":
        evidence["bc_only"]["training_episode_ids"].append(
            evaluations["teacher"]["closed_loop"]["episodes"][0]["episode_id"]
        )
    else:
        evaluations["bc_only"] = deepcopy(evaluations["trained"])
    assert not assess(evaluations, evidence)["task_learning"]["proven"]
