"""Hard output bounds, optimizer transactions, anchor separation and restore."""

from copy import deepcopy

import pytest
import torch

from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.training.rl.common.rlt_assets import FEATURE_IDENTITY_VERSION
from enactive.training.rl.common.rlt_offline_data import write_feature_cache
from enactive.training.rl.common.rlt_update_bound import (
    LIMITS,
    RLTUpdateBound,
    initialize_adam_state,
    update_bound_anchors,
    validate_update_bound,
)


def config():
    return {
        "z_dim": 4,
        "proprio_dim": 2,
        "action_dim": 2,
        "chunk_size": 5,
        "hidden_dim": 8,
        "action_encoding": {
            "version": "chunk_anchor_v1",
            "delta_mask": [True, False],
            "scale": [0.8, 0.05],
            "center": [0.0, 0.05],
            "source_to_robot_scale": [1.0, 1.0],
            "source_to_robot_offset": [0.0, 0.0],
        },
    }


def spec(**overrides):
    return {
        "features": "unused",
        "episode_ids": ["train"],
        "anchor_samples": 2,
        "anchor_seed": 1,
        "max_backtracks": 16,
        "max_joint_step_rad": 0.00025,
        "max_gripper_step_m": 0.00005,
        "max_joint_second_diff_step_rad": 0.00025,
        "max_joint_drift_rad": 0.01,
        "max_gripper_drift_m": 0.001,
        "max_joint_second_diff_increase_rad": 0.0005,
        **overrides,
    }


def fixture():
    torch.manual_seed(123)
    actor = RLTActor(**config())
    batch = {
        "obs": {
            "z_rl": torch.randn(2, 4),
            "proprio": torch.zeros(2, 2),
            "ref_chunk": torch.tensor([0.0, 0.05]).expand(2, 5, 2).clone(),
        },
        "valid_mask": torch.tensor([[True] * 5, [True, True, False, False, False]]),
    }
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.03)
    return actor, batch, optimizer


def hook(actor, batch, optimizer, settings):
    def apply(state):
        actor.load_state_dict(state)
        return actor.state_dict()

    bound = RLTUpdateBound(deepcopy(actor), batch, settings, apply_actor_state=apply)
    if settings.get("direction_projection"):
        bound.replay_anchors = batch
    optimizer.register_step_pre_hook(lambda opt, args, kwargs: bound.begin(opt, actor.state_dict(), [batch]))
    optimizer.register_step_post_hook(lambda opt, args, kwargs: bound.finish(opt, actor.state_dict()))
    return bound


def test_projection_preserves_free_axis_learning_at_active_d2_budget():
    actor, batch, optimizer = fixture()
    with torch.no_grad():
        actor.actor_mean.weight.zero_()
        actor.actor_mean.bias.zero_()
    optimizer.param_groups[0]["lr"] = 0.0001
    settings = spec(direction_projection={"max_iterations": 64, "margin_fraction": 0.01, "replay_scope": "window_all"})
    bound = hook(actor, batch, optimizer, settings)
    with torch.no_grad():
        actor.actor_mean.bias.reshape(5, 2)[2, 0] = 0.000499 / (2 * 0.8)
    before = bound.physical(actor.state_dict(), batch)
    actor.actor_mean.bias.grad = torch.zeros_like(actor.actor_mean.bias)
    actor.actor_mean.bias.grad.reshape(5, 2)[2, 0] = -1.0
    actor.actor_mean.bias.grad.reshape(5, 2)[:, 1] = -1.0
    optimizer.step()
    after = bound.physical(actor.state_dict(), batch)
    assert bound.applied == 1 and bound.rejected == 0
    assert bound.last["projected"] == 1 and bound.projected_updates == 1
    assert bound.last["projection_iterations"] > 0
    assert all(bound.last[k] <= settings[k] for k in LIMITS)
    assert (after - before)[batch["valid_mask"]][:, 1].mean() > 0
    assert optimizer.state[actor.actor_mean.bias]["step"].item() == 1
    restored_actor = RLTActor(**config())
    restored_actor.load_state_dict(bound.initial)
    restored = RLTUpdateBound(restored_actor, batch, settings, apply_actor_state=lambda state: state)
    restored.load_state_dict(bound.state_dict())
    assert restored.projected_updates == 1 and restored.applied == 1


@pytest.mark.parametrize(
    "projection",
    [
        {"max_iterations": 0, "margin_fraction": 0.01},
        {"max_iterations": 64, "margin_fraction": float("nan")},
        {"max_iterations": 64, "margin_fraction": 0.2},
        {"max_iterations": 64},
    ],
)
def test_invalid_direction_projection_is_rejected(projection):
    with pytest.raises(ValueError):
        validate_update_bound(spec(direction_projection=projection))


def test_replay_bound_reads_entire_window_without_replacement_or_rng_consumption():
    pytest.importorskip("rlinf")
    from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer
    from enactive.training.rl.common.rlt_replay import episode_trajectory, replay_bound_observations

    _, batch, _ = fixture()
    rows = []
    for i in range(2):
        count = int(batch["valid_mask"][i].sum())
        obs = {k: v[i : i + 1] for k, v in batch["obs"].items()}
        actions = torch.zeros(count, 2)
        rows.append(
            {
                "obs": obs,
                "next_obs": obs,
                "requested_normalized": actions,
                "requested_chunk_normalized": torch.zeros(5, 2),
                "requested_physical": actions,
                "executed_physical": actions,
                "robot_targets": actions,
                "valid_count": count,
                "source": "actor",
                "terminated": True,
                "bootstrap": False,
                "rewards": torch.zeros(count),
            }
        )
    buffer = TrajectoryReplayBuffer(seed=123, sample_window_size=200, cache_size=200)
    try:
        buffer.add_trajectories([episode_trajectory(rows, chunk_size=5, action_dim=2, policy_version=0)])
        rng = buffer.random_generator.get_state().clone()
        anchors = replay_bound_observations(buffer)
        assert torch.equal(rng, buffer.random_generator.get_state())
        assert torch.equal(anchors["valid_mask"], batch["valid_mask"])
        for k in batch["obs"]:
            assert torch.equal(anchors["obs"][k], batch["obs"][k])
    finally:
        buffer.close()


def assert_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_tree_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_tree_equal(x, y)
    else:
        assert a == b


def test_adam_step_is_bounded_in_physical_outputs_and_advances_moments_once():
    actor, batch, optimizer = fixture()
    bound = hook(actor, batch, optimizer, spec())
    rng = torch.get_rng_state().clone()
    for p in actor.parameters():
        p.grad = torch.ones_like(p)
    before = bound.physical(actor.state_dict(), batch)
    optimizer.step()
    after = bound.physical(actor.state_dict(), batch)
    assert torch.equal(rng, torch.get_rng_state())
    assert 0 < bound.last["scale"] < 1
    assert bound.applied == 1 and bound.rejected == 0
    assert (after - before)[batch["valid_mask"]][:, 0].abs().max() <= 0.00025
    assert (after - before)[batch["valid_mask"]][:, 1].abs().max() <= 0.00005
    assert all(bound.last[k] <= spec()[k] for k in LIMITS)
    assert all(s["step"].item() == 1 for s in optimizer.state.values())


@pytest.mark.parametrize("nonfinite", [False, True])
def test_rejection_restores_parameters_and_existing_adam_moments(nonfinite):
    actor, batch, optimizer = fixture()
    for p in actor.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()  # Existing momentum must also survive a refused proposal.
    bound = hook(actor, batch, optimizer, spec(max_backtracks=0, max_joint_step_rad=1e-15))
    old_weights, old_optim = deepcopy(actor.state_dict()), deepcopy(optimizer.state_dict())
    for p in actor.parameters():
        p.grad = torch.full_like(p, float("nan") if nonfinite else 1.0)
    optimizer.step()
    assert bound.exhausted and bound.last["scale"] == 0
    assert bound.last["budget_exhausted"] == 1
    assert bound.last["nonfinite_proposal"] == int(nonfinite)
    if not nonfinite:
        assert bound.last["failed/max_joint_step_rad"] == 1
    assert bound.rejected == 1 and bound.applied == 0
    assert_tree_equal(actor.state_dict(), old_weights)
    assert_tree_equal(optimizer.state_dict(), old_optim)


def test_d2_measurements_exclude_padding_and_enforce_cumulative_initial_budget():
    actor, batch, optimizer = fixture()
    bound = RLTUpdateBound(deepcopy(actor), batch, spec())
    bound.begin(optimizer, actor.state_dict(), [batch])
    outputs = [v.clone() for v in bound.before_outputs]
    outputs[-1][1, 2:] += 100
    assert all(v == 0 for v in bound.measurements(outputs).values())
    outputs[-1][0, 2, 0] += 0.002
    measured = bound.measurements(outputs)
    assert measured["max_joint_second_diff_increase_rad"] > spec()["max_joint_second_diff_increase_rad"]


def test_bound_state_restore_preserves_initial_reference_and_rejection_status():
    actor, batch, optimizer = fixture()
    bound = hook(actor, batch, optimizer, spec())
    for p in actor.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    restored = RLTUpdateBound(RLTActor(**config()), batch, spec())
    restored.actor.load_state_dict(bound.initial)
    restored.initial = deepcopy(bound.initial)
    restored.load_state_dict(bound.state_dict())
    assert_tree_equal(restored.state_dict(), bound.state_dict())
    state = deepcopy(bound.state_dict())
    state["initial_actor"]["actor_mean.bias"].add_(1.0)
    with pytest.raises(ValueError, match="initial actor changed"):
        restored.load_state_dict(state)


def test_exhausted_update_bound_rejects_candidate_even_if_holdout_passes(tmp_path, monkeypatch):
    pytest.importorskip("rlinf")
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker
    import enactive.training.rl.common.rlt_guard as guard

    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create(
        {
            "training": {"candidate_guard": {}, "candidate_guard_digest": "fixed"},
            "runner": {"logger": {"log_path": str(tmp_path)}},
            "contract_digest": "fixed",
        }
    )
    worker.candidate_pending, worker.training_paused = True, False
    worker.update_step, worker.accepted_version = 8, 0
    worker.accepted_actor = {"weight": torch.tensor([1.0])}
    worker.update_bound = SimpleNamespace(exhausted=True, applied=1, rejected=1, minimum_scale=0.125)
    worker.guard_data = worker.guard_baseline = {}
    worker._cpu_candidate_actor = lambda: None
    worker._candidate_actor_state = lambda: {"weight": torch.tensor([2.0])}
    worker.status = lambda: {"training_paused": worker.training_paused}
    worker.tracking = SimpleNamespace(admission=lambda *args: None)
    monkeypatch.setattr(guard, "evaluate_guard", lambda *args: {"passed": True, "datasets": {}})
    report = worker.admit_candidate()
    assert not report["passed"] and not report["update_bound"]["passed"]
    assert worker.training_paused and not worker.candidate_pending
    assert worker.accepted_version == 0
    assert torch.equal(worker.accepted_actor["weight"], torch.tensor([1.0]))


def test_training_anchor_identity_rejects_holdout_overlap_and_modified_inputs(tmp_path):
    actor, batch, _ = fixture()
    rows = [
        {
            "obs": {k: v[i] for k, v in batch["obs"].items()},
            "valid_mask": batch["valid_mask"][i],
            "episode_id": ep,
            "frame_index": i,
        }
        for i, ep in enumerate(["train", "holdout"])
    ]
    root = tmp_path / "features"
    write_feature_cache(
        rows, root, actor_config=config(), feature={"version": FEATURE_IDENTITY_VERSION, "identity": "fixed"}, reference_horizon=5, source={}
    )
    contract = {"actor": config(), "feature": {"version": FEATURE_IDENTITY_VERSION, "identity": "fixed"}}
    settings = spec(features=str(root), episode_ids=["train", "holdout"])
    guard = {"datasets": [{"kind": "features", "path": str(root), "episode_ids": ["holdout"]}]}
    with pytest.raises(ValueError, match="overlap"):
        update_bound_anchors(settings, contract, guard)
    settings["episode_ids"] = ["train"]
    # Two distinct training samples are required; duplicate the training row
    # with a different frame identity, keeping holdout physically separate.
    training_root = tmp_path / "training"
    training_rows = [dict(rows[0], frame_index=i) for i in range(2)]
    write_feature_cache(
        training_rows,
        training_root,
        actor_config=config(),
        feature={"version": FEATURE_IDENTITY_VERSION, "identity": "fixed"},
        reference_horizon=5,
        source={},
    )
    settings["features"] = str(training_root)
    anchors, identity = update_bound_anchors(settings, contract, guard)
    assert len(anchors["valid_mask"]) == 2 and len(identity) == 64
    (training_root / "sample-00000000.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="sample identity differs"):
        update_bound_anchors(settings, contract, guard)


@pytest.mark.parametrize(
    "change",
    [
        {"max_joint_step_rad": float("nan")},
        {"max_backtracks": -1},
        {"max_backtracks": 1.5},
        {"episode_ids": []},
        {"unknown": 1},
    ],
)
def test_invalid_bound_configuration_fails_closed(change):
    with pytest.raises(ValueError):
        validate_update_bound(spec(**change))


@pytest.mark.parametrize("optimizer_type", [torch.optim.Adam, torch.optim.AdamW])
@pytest.mark.parametrize("amsgrad", [False, True])
def test_adam_materialization_preserves_exact_first_update(optimizer_type, amsgrad):
    model = torch.nn.Linear(3, 2)
    reference = deepcopy(model)
    options = {"lr": 3e-5, "weight_decay": 0.1, "amsgrad": amsgrad}
    optimizer = optimizer_type(model.parameters(), **options)
    reference_optimizer = optimizer_type(reference.parameters(), **options)
    rng = torch.get_rng_state().clone()

    initialize_adam_state(optimizer)
    assert_tree_equal(model.state_dict(), reference.state_dict())
    assert torch.equal(rng, torch.get_rng_state())
    assert all(p.grad is None for p in model.parameters())
    assert optimizer.param_groups[0]["lr"] == options["lr"]
    assert optimizer.param_groups[0]["weight_decay"] == options["weight_decay"]
    assert all(torch.count_nonzero(value) == 0 for state in optimizer.state.values() for value in state.values())

    for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
        actual.grad = expected.grad = torch.full_like(actual, 0.25)
    optimizer.step()
    reference_optimizer.step()
    assert_tree_equal(model.state_dict(), reference.state_dict())
    assert_tree_equal(optimizer.state_dict(), reference_optimizer.state_dict())


def test_dcp_roundtrip_after_first_actor_rejection_keeps_zero_moments(tmp_path):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    actor, batch, actor_optimizer = fixture()
    model = torch.nn.ModuleDict({"actor": actor, "critic": torch.nn.Linear(4, 1)})
    critic_optimizer = torch.optim.Adam(model["critic"].parameters(), lr=0.01)
    optimizers = [actor_optimizer, critic_optimizer]
    for optimizer in optimizers:
        initialize_adam_state(optimizer)
    actor_before = deepcopy(actor.state_dict())
    optimizer_before = deepcopy(actor_optimizer.state_dict())
    bound = hook(actor, batch, actor_optimizer, spec(max_backtracks=0, max_joint_step_rad=1e-15))
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    for optimizer in optimizers:
        optimizer.step()
    assert bound.rejected == 1 and bound.applied == 0
    assert_tree_equal(actor.state_dict(), actor_before)
    assert_tree_equal(actor_optimizer.state_dict(), optimizer_before)
    assert all(state["step"] == 1 for state in critic_optimizer.state.values())

    model_state, optimizer_state = get_state_dict(model, optimizers)
    directory = tmp_path / "checkpoint"
    dcp.save({"model": model_state, "optimizers": optimizer_state}, checkpoint_id=directory)
    restored = deepcopy(model)
    restored_optimizers = [
        torch.optim.Adam(restored["actor"].parameters(), lr=0.03),
        torch.optim.Adam(restored["critic"].parameters(), lr=0.01),
    ]
    for optimizer in restored_optimizers:
        initialize_adam_state(optimizer)
    model_state, optimizer_state = get_state_dict(restored, restored_optimizers)
    state = {"model": model_state, "optimizers": optimizer_state}
    dcp.load(state, checkpoint_id=directory)
    set_state_dict(restored, restored_optimizers, model_state_dict=state["model"], optim_state_dict=state["optimizers"])
    assert_tree_equal(restored.state_dict(), model.state_dict())
    for actual, expected in zip(restored_optimizers, optimizers, strict=True):
        assert_tree_equal(actual.state_dict(), expected.state_dict())

    # Restored step zero must produce the same first update as untouched Adam.
    reference = deepcopy(actor)
    reference_optimizer = torch.optim.Adam(reference.parameters(), lr=0.03)
    for actual, expected in zip(restored["actor"].parameters(), reference.parameters(), strict=True):
        actual.grad = expected.grad = torch.full_like(actual, 0.25)
    restored_optimizers[0].step()
    reference_optimizer.step()
    assert_tree_equal(restored["actor"].state_dict(), reference.state_dict())
    assert_tree_equal(restored_optimizers[0].state_dict(), reference_optimizer.state_dict())
