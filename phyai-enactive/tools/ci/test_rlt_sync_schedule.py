"""Original synchronous planner, chunk storage, rollout gate and resume contracts."""

from contextlib import nullcontext
from copy import deepcopy
import asyncio
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("rlinf")
from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer
from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACFSDPPolicy
from enactive.training.rl.algorithms.rlt_config import validate_rlinf_schedule
from enactive.training.rl.common.rlt_schedule import schedule_state, restore_schedule_state, scheduled_source
from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker, EnactiveRLTRolloutWorker
from enactive.training.rl.launcher import build_rlinf_config
from tools.ci.test_rlt_resume import _config
from tools.ci.test_rlt_session import row, config as actor_config


def test_original_schedule_defaults_reach_native_owner(tmp_path):
    cfg = _config(tmp_path)
    cfg["training"]["schedule"] = "rlinf"
    actual = build_rlinf_config(
        cfg, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
    )
    algorithm = actual["algorithm"]
    assert algorithm["update_epoch"] == 5
    assert algorithm["rlt_schedule"] == {
        "enable": True,
        "warmup_min_size": 10000,
        "warmup_post_collect_updates": 30000,
        "max_updates_per_train_step": 400,
        "train_every_transitions": 5,
        "train_every_episodes": 0,
    }
    assert algorithm["actor_weight_schedule"] == {
        "enable": True,
        "warmup_updates": 20000,
        "ramp_updates": 50000,
        "warmup_bc_weight": 7.0,
        "online_bc_weight": 2.5,
        "warmup_q_weight": 0.05,
        "online_q_weight": 0.45,
    }
    assert algorithm["replay_buffer"]["sample_window_size"] == 50000
    assert actual["summary"]["replay_transitions"] == 50000
    assert "updates_per_episode" not in actual["summary"]
    assert actual["contract"]["replay_layout"] == "one_requested_chunk_per_trajectory"


@pytest.mark.parametrize(
    "key,value",
    [
        ("updates_per_episode", 32),
        ("replay_episodes", 200),
        ("min_replay_episodes", 1),
        ("online_q_warmup_updates", 0),
        ("online_exploration_max_scale", 1),
    ],
)
def test_rlinf_schedule_rejects_conflicting_units(key, value):
    with pytest.raises(ValueError, match="conflicts"):
        validate_rlinf_schedule({"schedule": "rlinf", key: value}, {})


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("training", "replay_transitions", True),
        ("training", "checkpoint_keep_last", -1),
        ("training", "checkpoint_keep_last", 1.5),
        ("algorithm", "update_epoch", 5.5),
        ("rlt_schedule", "warmup_min_size", True),
        ("rlt_schedule", "max_updates_per_train_step", 0),
        ("rlt_schedule", "enable", False),
        ("actor_weight_schedule", "warmup_updates", 1.1),
        ("actor_weight_schedule", "warmup_q_weight", float("nan")),
    ],
)
def test_schedule_types_and_bounds_are_strict(section, key, value):
    training, algorithm = {"schedule": "rlinf"}, {}
    if section == "training":
        training[key] = value
    elif section == "algorithm":
        algorithm[key] = value
    else:
        algorithm[section] = {key: value}
    with pytest.raises(ValueError):
        validate_rlinf_schedule(training, algorithm)


def worker(tmp_path, monkeypatch, *, minimum=3, warmup=11, cap=5):
    import rlinf.workers.actor.fsdp_rlt_ac_policy_worker as upstream

    # Single-rank collective / GPU synchronization are process boundaries only.
    monkeypatch.setattr(upstream, "all_reduce_dict", lambda values, **kw: values)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    w = object.__new__(EnactiveRLTActorWorker)
    w.cfg = OmegaConf.create(
        {
            "algorithm": {
                "update_epoch": 5,
                "replay_buffer": {"sample_window_size": 5},
                "rlt_schedule": {
                    "enable": True,
                    "warmup_min_size": minimum,
                    "warmup_post_collect_updates": warmup,
                    "max_updates_per_train_step": cap,
                    "train_every_transitions": 5,
                    "train_every_episodes": 0,
                },
            },
            "training": {"schedule": "rlinf", "journal_dir": str(tmp_path)},
            "summary": {"chunk_size": 3, "action_dim": 2},
            "rollout": {"mode": "train"},
            "runner": {"only_eval": False},
            "actor": {"global_batch_size": 2, "micro_batch_size": 2},
            "accepted_contracts": ["same"],
            "contract_digest": "same",
        }
    )
    w.use_rlt_schedule = True
    w.rlt_schedule_cfg = w.cfg.algorithm.rlt_schedule
    w.update_step = 0
    for key in (
        "transitions_since_train",
        "episodes_since_train",
        "total_transitions_added",
        "total_episodes_added",
        "pending_update_budget",
    ):
        setattr(w, key, 0)
    w._warmup_ready_total_transitions = w._warmup_ready_total_episodes = None
    w.last_schedule_metrics = {}
    w.pending_updates = w.training_paused = w.candidate_pending = False
    w.accepted_actor = None
    w.ingested = set()
    w.device = "cpu"
    w._world_size = 1
    w.critic_actor_ratio = 4
    w.demo_buffer = None
    w.replay_buffer = TrajectoryReplayBuffer(seed=12, cache_size=5, sample_window_size=5)
    w.model = torch.nn.Linear(1, 1)
    w.qf_optimizer = torch.optim.Adam(w.model.parameters(), lr=0.01)
    w.events = []

    def update(self, train_actor=True):
        # Actual Adam/RNG state, small synthetic loss: this tests burst/recovery,
        # not SAC math (covered by the existing native-vs-original loss test).
        batch = self.replay_buffer.sample(2)
        x = batch["actions"].mean().reshape(1, 1) + torch.rand(1, 1)
        loss = self.model(x).square().mean()
        self.qf_optimizer.zero_grad()
        loss.backward()
        self.qf_optimizer.step()
        event = (self.update_step, self.update_step % 4 == 0, float(loss.detach()))
        self.events.append(event)
        return {"loss": event[2]}

    w.update_one_epoch = MethodType(update, w)
    w.process_train_metrics = lambda values: {k: (v[-1] if isinstance(v, list) else v) for k, v in values.items()}
    w.tracking = SimpleNamespace(url=None, schedule=lambda *a, **k: None, update=lambda *a, **k: None)
    w.bc_target_receipt = lambda: None
    w.validate_bc_target_receipt = lambda receipt: None
    w.worker_timer = lambda *a, **k: nullcontext()
    return w


def add(w, counts, *, success=False):
    rows = [row(n) for n in counts]
    for i, item in enumerate(rows):
        item["requested_chunk_normalized"].fill_(w.total_transitions_added + i + 1)
        item["requested_normalized"] = item["requested_chunk_normalized"][: item["valid_count"]].clone()
        item.update(terminated=success and i == len(rows) - 1, bootstrap=not (success and i == len(rows) - 1))
    w._add_episode_to_replay(rows, w.update_step)
    w.pending_updates = True


def test_chunk_count_readiness_window_and_original_burst_boundary(tmp_path, monkeypatch):
    w = worker(tmp_path, monkeypatch)
    try:
        add(w, [1, 3])
        assert w.total_transitions_added == w.replay_buffer.total_samples == 2  # not four executed primitives
        w.run_training()
        assert w.update_step == 0 and w.last_schedule_metrics["rlt/skip_reason"] == 1
        add(w, [2], success=True)
        w.run_training()
        assert w.update_step == 5 and w.status()["actor_updates"] == 2
        assert w._warmup_ready_total_transitions == 3
        assert w.pending_update_budget == 6
        # One later empty collection consumes one capped burst of existing debt.
        w.pending_updates = True
        w.run_training()
        assert w.update_step == 10 and w.pending_update_budget == 1
        add(w, [3] * 5)
        assert w.total_transitions_added == 8 and w.replay_buffer.total_samples == 8
        assert len(w.replay_buffer._trajectory_id_list[-5:]) == 5
        assert min(w.replay_buffer.sample(5)["actions"].flatten()).item() >= 4
        w.run_training()
        assert w.update_step == 15 and w.pending_update_budget == 1
        assert [u for u, actor, _ in w.events if actor] == [0, 4, 8, 12]
    finally:
        w.replay_buffer.close()


def test_original_weight_boundaries():
    from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACLossMixin

    spec = validate_rlinf_schedule({"schedule": "rlinf"}, {})
    w = SimpleNamespace(cfg=OmegaConf.create({"algorithm": {"actor_weight_schedule": spec["weights"]}}))
    for u, progress in [(0, 0), (19999, 0), (20000, 1 / 50000), (29999, 0.2), (69999, 1), (70000, 1)]:
        w.update_step = u
        bc, q, _ = RLTACLossMixin._actor_objective_weights(w)
        assert bc == pytest.approx(7 - 4.5 * progress)
        assert q == pytest.approx(0.05 + 0.4 * progress)


@pytest.mark.parametrize("overflow", [False, True])
def test_ready_anchor_and_rng_restore_preserve_future_original_bursts(tmp_path, monkeypatch, overflow):
    w = worker(tmp_path / "full", monkeypatch)
    resumed = worker(tmp_path / "resumed", monkeypatch)

    def save_upstream(self, path, step):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.model.state_dict(), "adam": self.qf_optimizer.state_dict()}, path / "small.pt")
        self.replay_buffer.save_checkpoint(str(path / "replay"))

    def load_upstream(self, path):
        state = torch.load(Path(path) / "small.pt", weights_only=False)
        self.model.load_state_dict(state["model"])
        self.qf_optimizer.load_state_dict(state["adam"])
        self.replay_buffer.load_checkpoint(str(Path(path) / "replay"))

    monkeypatch.setattr(RLTACFSDPPolicy, "save_checkpoint", save_upstream)
    monkeypatch.setattr(RLTACFSDPPolicy, "load_checkpoint", load_upstream)
    try:
        torch.manual_seed(3)
        add(w, [1, 3, 2], success=True)
        w.run_training()  # u=5: actor count is ceil(5/4), ready anchor=3, debt=6
        if overflow:
            add(w, [3] * 5)
            w.run_training()
        checkpoint_step = w.update_step
        w.save_state(tmp_path / "checkpoint")

        def follow(target):
            follow_rows = [row(3) for _ in range(5)]
            target._add_episode_to_replay(follow_rows, target.update_step)
            for _ in range(3):
                target.pending_updates = True
                target.run_training()
            return (
                deepcopy(target.model.state_dict()),
                deepcopy(target.qf_optimizer.state_dict()),
                torch.get_rng_state().clone(),
                schedule_state(target),
            )

        expected = follow(w)
        resumed.load_state(tmp_path / "checkpoint")
        actual = follow(resumed)

        def equal(a, b):
            if isinstance(a, torch.Tensor):
                assert torch.equal(a, b)
            elif isinstance(a, dict):
                assert a.keys() == b.keys()
                for key in a:
                    equal(a[key], b[key])
            elif isinstance(a, (tuple, list)):
                assert len(a) == len(b)
                for x, y in zip(a, b):
                    equal(x, y)
            else:
                assert a == b

        equal(expected, actual)
        assert resumed.update_step == w.update_step == (21 if overflow else 16)
        assert resumed.events == w.events[checkpoint_step:]
        assert torch.equal(
            resumed.replay_buffer.random_generator.get_state(), w.replay_buffer.random_generator.get_state()
        )
    finally:
        w.replay_buffer.close()
        resumed.replay_buffer.close()


def test_native_timeout_completes_episode_without_changing_td_bootstrap(tmp_path, monkeypatch):
    w = worker(tmp_path, monkeypatch)
    try:
        terminal = row(2)
        terminal.update(terminated=False, truncated=True, bootstrap=False)
        w._add_episode_to_replay([terminal], 0)
        batch = w.replay_buffer.sample(1)
        assert w.total_episodes_added == 1
        assert batch["dones"].all() and batch["truncations"].all()
        assert not batch["terminations"].any() and not batch["forward_inputs"]["bootstrap"].any()
        assert int(batch["forward_inputs"]["valid_mask"].sum()) == 2
    finally:
        w.replay_buffer.close()


def test_original_10000_30000_400_planner_boundary(tmp_path, monkeypatch):
    w = worker(tmp_path, monkeypatch, minimum=10000, warmup=30000, cap=400)
    try:
        # Counter inputs isolate the real planner; no fake 30k optimizer run.
        w.total_transitions_added = w.replay_buffer._total_samples = 9999
        assert w._rlt_updates_to_run()[0] == 0
        w.total_transitions_added = w.replay_buffer._total_samples = 10000
        assert w._rlt_updates_to_run()[0] == 400
        assert w.pending_update_budget == 30000
        assert w._warmup_ready_total_transitions == 10000
        w.update_step = 29999
        assert w._rlt_updates_to_run()[0] == 1
        w.update_step = 30000
        assert w._rlt_updates_to_run()[0] == 0
        w.total_transitions_added = w.replay_buffer._total_samples = 10004
        assert w._rlt_updates_to_run()[0] == 0
        w.total_transitions_added = w.replay_buffer._total_samples = 10005
        assert w._rlt_updates_to_run()[0] == 5
        assert w.pending_update_budget == 5
    finally:
        w.replay_buffer.close()


@pytest.mark.parametrize("bad", [None, {"version": 1}, {"version": 0}])
def test_missing_schedule_resume_state_rejected(tmp_path, monkeypatch, bad):
    w = worker(tmp_path, monkeypatch)
    try:
        with pytest.raises(ValueError):
            restore_schedule_state(w, bad)
    finally:
        w.replay_buffer.close()


def test_native_rollout_routes_reference_but_preserves_actor_draw(tmp_path, monkeypatch):
    from enactive.modeling.models.common.rlt_actor import RLTActor

    cfg = OmegaConf.create(
        {
            "algorithm": {"rlt_schedule": {"enable": True, "warmup_post_collect_updates": 30000}},
            "training": {},
            "runner": {"only_eval": False},
        }
    )
    actor = RLTActor(**actor_config())
    observation = row()["obs"]
    w = SimpleNamespace(
        cfg=cfg,
        actor=actor,
        device="cpu",
        features=SimpleNamespace(stream_capabilities=SimpleNamespace(supports_stateful_policy=False)),
        features_for=lambda *a, **k: deepcopy(observation),
    )

    class Handle:
        def __init__(self, value):
            self.value = value

        async def async_wait(self):
            return self.value

    class Channel:
        def __init__(self, values=()):
            self.values, self.output = iter(values), []

        def get(self, **k):
            return Handle(next(self.values))

        def put(self, value, **k):
            self.output.append(value)

    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_: 0)
    for version in (29999, 30000):
        w.version = version
        torch.manual_seed(42)
        with torch.no_grad():
            candidate = actor(observation, deterministic=False)
        expected_rng = torch.get_rng_state().clone()
        torch.manual_seed(42)
        sink = Channel()
        asyncio.run(
            EnactiveRLTRolloutWorker.generate(
                w, Channel([{"kind": "act", "source": "actor", "raw": {}}, {"kind": "end"}]), sink
            )
        )
        expected = actor.reference(observation) if version < 30000 else candidate
        assert torch.equal(sink.output[0]["requested_normalized"], expected[0])
        assert sink.output[0]["source"] == ("vla" if version < 30000 else "actor")
        assert torch.equal(expected_rng, torch.get_rng_state())
    assert scheduled_source(cfg, "human", 0) == "human"
    cfg.runner.only_eval = True
    assert scheduled_source(cfg, "actor", 0) == "actor"


def test_actual_collector_records_routed_source_and_repeat_sequence(tmp_path):
    from tools.ci.test_rlt_control_collection import (
        Env,
        receipt,
        worker as collect_worker,
        collect,
        ASK_A,
        POSE_A,
        CHUNK,
    )

    env = Env([receipt(CHUNK, terminated=True, q_eligible=True)])
    env.begin_episode = lambda: {"episode_id": "original-catalogue-0", "training_episode_sequence": 40}
    sources = []
    execute = env.execute

    def save_source(actions, **kwargs):
        sources.append(kwargs["source"])
        return execute(actions, **kwargs)

    env.execute = save_source
    w = collect_worker(tmp_path, env, [(ASK_A, POSE_A)], guard=False)
    infer = w._infer

    async def routed(*args, **kwargs):
        result = await infer(*args, **kwargs)
        return {**result, "source": "vla"}

    w._infer = routed
    result = collect(w)
    metadata, rows, _ = w.journal.read(result["episode_id"])
    assert metadata["environment_episode_id"] == "original-catalogue-0"
    assert metadata["environment_episode_sequence"] == 40
    assert sources == ["vla"] and rows[0]["source"] == "vla" and not w.execution_versions
    done = []
    env.complete_episode = lambda identity, **kwargs: done.append((identity, kwargs))
    w.cfg.accepted_contracts = ["test"]
    w.complete_episode(result["episode_id"])
    assert done == [("original-catalogue-0", {"sequence": 40})]
