"""Exercise leased ARX recording and mixed native replay without ROS or live HTTP."""

import asyncio
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import faulthandler
import io
import json
from types import SimpleNamespace
import threading
import uuid

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import pytest
import torch

from enactive.data.dagger.arx_recording import capture_digest, recording_episode_id
from enactive.modeling.models.common.rlt_action import RLTActionEncoding
from enactive.runtime.simulator.arx_rlt import ArxRLTClient, ArxRLTExecutor, ArxRLTRequestError, RLTControlSuperseded
from enactive.training.rl.common.rlt_arx_human import HUMAN_ACTION_SEMANTICS, human_replay_contract
from enactive.training.rl.common.rlt_arx_replay import ARX_REPLAY_SEMANTICS, EXECUTED_CRITIC_ACTION
from enactive.training.rl.common.rlt_journal import PAIRED_TERMINAL_EVIDENCE, EpisodeJournal
from enactive.training.rl.common.rlt_phase_rtc import RTCPrefixSuperseded
from enactive.training.rl.common.rlt_replay import episode_trajectory
from enactive.training.rl.env_workers.arx import ArxRLEnvironment
from tools.ci.test_arx_rlt_executor import FakeRobot

pytest.importorskip("rlinf")
h5py = pytest.importorskip("h5py")

CHECKPOINT = "/arx-test-checkpoint"
TASK = "fixture insertion"
ENCODING = {
    "version": "chunk_anchor_v1",
    "gripper_unit": "rad",
    "delta_mask": [True] * 6 + [False] + [True] * 6 + [False],
    "scale": [0.5] * 6 + [1.5] + [0.5] * 6 + [1.5],
    "center": [0.0] * 6 + [-1.5] + [0.0] * 6 + [-1.5],
    "source_to_robot_scale": [1.0] * 14,
    "source_to_robot_offset": [0.0] * 14,
}
ACTOR = {
    "action_dim": 14, "proprio_dim": 14, "chunk_size": 3, "z_dim": 4, "hidden_dim": 16, "action_encoding": ENCODING,
}
HUMAN = human_replay_contract(
    {"action_semantics": HUMAN_ACTION_SEMANTICS},
    {"enabled": True, "gripper_closure": {
        "movement_threshold_rad": 0.005,
        "grippers": [{"dimension": 13, "open_rad": -2.8, "closed_rad": 0.0}],
    }},
    ENCODING,
)
CONTRACT = {
    "replay_semantics": ARX_REPLAY_SEMANTICS,
    "terminal_semantics": PAIRED_TERMINAL_EVIDENCE,
    "critic_action": EXECUTED_CRITIC_ACTION,
    "actor": ACTOR,
    "human_critic": HUMAN,
}


def write_recording(path, start, *, bad=None):
    frames = 8
    emit = io.BytesIO()
    Image.new("RGB", (12, 8), (51, 76, 99)).save(emit, format="JPEG")
    jpeg = np.frombuffer(emit.getvalue(), dtype=np.uint8)
    ref = np.rint((1000 + np.arange(frames) / (15 if bad == "slow" else 30)) * 1e9).astype(np.int64)
    source = np.repeat(ref[:, None], 5, axis=1)
    source[:, 1] += 5_000_000
    if bad == "gap":
        # One causal boundary is missing even though overall rate remains within tolerance.
        source[3, 3:] = source[2, 3:]
    qpos = np.zeros((frames, 14), dtype=np.float32)
    qpos[:, 0] = np.arange(frames) * 0.01
    qpos[:, 6] = -1.1
    qpos[:, 13] = np.minimum(-1.35, -1.4 + np.arange(frames) * 0.025)
    ids = np.arange(frames * 5).reshape(frames, 5)
    if bad == "repeat":
        ids[1, 0] = ids[0, 0]
    with h5py.File(path, "w") as capture:
        capture.attrs.update(
            complete=True, sim=False, recording_mode="raw_first", raw_schema="arx_independent_raw_v1",
            session_id="capture-one", source_episode_id=recording_episode_id(start["session_id"], start["segment_id"]),
            source_session_id="foreign" if bad == "owner" else start["session_id"],
            source="rlt_dagger", checkpoint=CHECKPOINT, task=TASK, fps=30,
            raw_alignment_report=json.dumps({"complete": True, "errors": []}),
        )
        capture["timestamps/reference_source_ns"] = ref
        capture["timestamps/source_ns"] = source
        capture["timestamps/received_monotonic_ns"] = source + 1_000_000_000
        capture["source_sample_id"] = ids
        capture["observations/qpos"] = qpos
        for camera in ("head", "left_wrist", "right_wrist"):
            images = capture.create_dataset(
                "observations/images/" + camera, (frames,), dtype=h5py.vlen_dtype(np.dtype("uint8")),
            )
            for index in range(frames):
                images[index] = jpeg
    return qpos


class TeachingRobot(FakeRobot):
    chunk_execute_horizon = 3

    def __init__(self, root):
        super().__init__(root)
        self.teaching = False
        self.observe_count = 0

    def get_observation(self, *, fresh):
        assert not self.teaching, "The RLT collector must not poll teaching observations"
        self.observe_count += 1
        observation = super().get_observation(fresh=fresh)
        if self.targets:
            observation["proprio_state"] = np.asarray(self.targets[-1][0], dtype=np.float32)
        return observation

    def commit_rlt_prefix(self, targets):
        assert not self.teaching
        return targets.copy()

    def execute_rlt_step(self, target, *, trajectory_id, committed=False):
        assert not self.teaching
        return super().execute_rlt_step(target, trajectory_id=trajectory_id)

    def rlt_takeover_supported(self):
        return True

    def set_rlt_teaching(self, enabled):
        self.teaching = enabled


@contextmanager
def in_process_env(
    tmp_path, monkeypatch, *, failed_end=False, bad_recording=None, phased_replay=None, vla_warmup=None,
    max_episode_steps=1200,
):
    from enactive.data.dagger import arx_recording
    import enactive.runtime.simulator.arx_rlt as wire

    token = tmp_path / "executor.token"
    token.write_text("x" * 40)
    recorder_token = tmp_path / "recorder.token"
    recorder_token.write_text("r" * 40)
    robot = TeachingRobot(tmp_path)
    executor = ArxRLTExecutor(robot, idle=lambda: True, on_claim=lambda: None, token_file=token)
    quit_tick = threading.Event()
    state = {"calls": [], "wire_calls": [], "archive": tmp_path / "actual_recorder.hdf5"}

    def tick():
        while not quit_tick.wait(0.001):
            executor.tick()

    thread = threading.Thread(target=tick, daemon=True)
    thread.start()

    class Client:
        decode_observation = staticmethod(ArxRLTClient.decode_observation)

        def __init__(self, *args, **kwargs):
            pass

        def health(self):
            return executor.health()

        def observation(self, instruction):
            return self.decode_observation(self.request("observe"), instruction)

        def request(self, operation, **body):
            state["wire_calls"].append(operation)
            return executor.submit(
                operation, {"request_id": uuid.uuid4().hex, "owner": "fixture-owner", **body}, timeout=4,
            )

    monkeypatch.setattr(wire, "ArxRLTClient", Client)

    def recorder_reply(operation, body):
        state["calls"].append(operation)
        if operation == "start":
            assert executor.health()["teaching"]
            assert env._status["human_control"]
            assert body["data_route"] == "rlt" and body["hardware_episode_id"] == env.episode_id
            state["start"] = body
            state["recording_id"] = recording_episode_id(body["session_id"], body["segment_id"])
        identity = {"episode_id": state["recording_id"], "capture_id": "capture-one"}
        if operation == "start":
            return {**identity, "recording": True, "frames": 0}
        if operation == "heartbeat":
            assert executor.health()["teaching"]
            return {**identity, "recording": True, "frames": 8}
        if operation == "end":
            assert executor.health()["teaching"], "Close the recorder before native handback"
            return {**identity, "boundary_closed": not failed_end, "keep": body["keep"]}
        assert operation == "status" and not executor.health()["leased"]
        state["commands_at_archive"] = len(robot.targets)
        state["qpos"] = write_recording(state["archive"], state["start"], bad=bad_recording)
        return {
            **identity, "data_route": "rlt", "run_id": state["start"]["run_id"],
            "training_episode_id": state["start"]["session_id"], "conversion_state": "DONE", "boundary_closed": True,
            "hdf5_path": str(state["archive"]),
        }

    class RecorderTransport:
        def open(self, request, *, timeout):
            assert request.get_header("Authorization") == "Bearer " + recorder_token.read_text()
            assert request.get_method() == "POST" and timeout > 0
            path = request.full_url.removeprefix("http://127.0.0.1:9002/api/internal/recordings/")
            if path != "start":
                capture, operation = path.split("/")
                assert capture == state["recording_id"]
            else:
                operation = path
            return io.BytesIO(json.dumps(recorder_reply(operation, json.loads(request.data))).encode())

    monkeypatch.setattr(arx_recording, "build_opener", lambda *handlers: RecorderTransport())
    try:
        env = ArxRLEnvironment({
            "instruction": TASK, "checkpoint": CHECKPOINT, "mode": "executor", "rollout_mode": "train",
            "motion_enabled": True, "chunk_size": 3, "executor_url": "http://127.0.0.1:9001",
            "executor_token_file": str(token), "run_output_dir": str(tmp_path / "run"), "action_encoding": ENCODING,
            "max_episode_steps": max_episode_steps,
            "human_recording": {"url": "http://127.0.0.1:9002/api/internal/recordings", "token_file": str(recorder_token)},
            "human_critic": HUMAN,
            "contract_identity": {"robot_config_sha256": capture_digest(robot.config_path), "model_hz": 30},
            **({"phased_replay": phased_replay} if phased_replay else {}),
            **({"vla_warmup": vla_warmup} if vla_warmup else {}),
        })
        try:
            yield env, robot, state
        finally:
            env.close()
    finally:
        quit_tick.set()
        thread.join(2)
        assert not thread.is_alive()


def control(env, action):
    return env.control({"action": action, "episode_id": env.episode_id, "request_id": uuid.uuid4().hex})


def feature_reply(raw):
    state = torch.as_tensor(raw["proprio_state"], dtype=torch.float32).clone()
    obs = {
        "z_rl": torch.ones(1, 4) * float(state[0]),
        "proprio": state[None],
        "ref_chunk": state.repeat(3, 1)[None],
    }
    policy = state.repeat(3, 1)
    return {
        "obs": obs, "policy_version": 1, "coverage": {},
        "requested_physical": policy,
        "requested_normalized": RLTActionEncoding(14, ENCODING).encode(policy[None], state[None])[0],
    }


def collect(tmp_path, env, outcome, *, model_after=False):
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTEnvWorker

    worker = object.__new__(EnactiveRLTEnvWorker)
    worker.cfg = OmegaConf.create({
        "contract": CONTRACT, "contract_digest": "test", "summary": {"chunk_size": 3, "action_dim": 14},
        "training": {"save_video": False}, "runner": {"logger": {"log_path": str(tmp_path)}},
        "rollout": {"mode": "train"},
    })
    worker.environment = env
    worker.journal = EpisodeJournal(tmp_path / "journal")
    worker.execution_versions = []

    async def infer(raw, kind, *args):
        if kind == "human_features":
            assert not env.lease_claimed
            assert len(raw["source_sample_ids"]) == 5
        return feature_reply(raw)

    worker._infer = infer
    begin = env.begin_human_recording
    execute = env.execute

    def start_recorder(root):
        begin(root)
        old_obs_count = env._observation["control_generation"]
        control(env, "takeover")
        env._human._last_heartbeat = 0
        env._human.heartbeat()
        intercepted = env.execute(np.zeros((1, 14)), source="vla", policy_version=1, expected_generation=old_obs_count)
        assert intercepted["handover"] and not intercepted["truncated"] and not len(intercepted["actions"])
        control(env, "resume")
        stale = env.execute(np.zeros((1, 14)), source="vla", policy_version=1, expected_generation=old_obs_count)
        assert stale["handover"] and not len(stale["actions"])
        if not model_after:
            control(env, outcome)

    def execute_then_end(*args, **kwargs):
        receipt = execute(*args, **kwargs)
        if receipt["q_eligible"]:
            control(env, outcome)
        return receipt

    env.begin_human_recording = start_recorder
    if model_after:
        env.execute = execute_then_end

    class Channel:
        def put(self, body, **kwargs):
            assert body["kind"] == "end"

    env.set_ready()
    control(env, "start")
    result = asyncio.run(worker.collect(Channel(), None))
    return worker.journal, result


@pytest.mark.parametrize(("outcome", "model_after"), [("success", False), ("failure", False), ("success", True)])
def test_independent_capture_reaches_journal_and_original_learner(tmp_path, monkeypatch, outcome, model_after):
    from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer
    from enactive.training.rl.algorithms.rlt_ac import NativeRLTMaskedLoss
    from enactive.training.rl.policies.rlt import RLTActorCritic
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker

    with in_process_env(tmp_path, monkeypatch) as (env, robot, state):
        journal, result = collect(tmp_path, env, outcome, model_after=model_after)
    assert state["calls"] == ["start", "heartbeat", "end", "status"]
    assert result["reliable"] and result["human_chunks"] == 3
    assert bool(robot.targets) is model_after
    assert robot.observe_count == 3 + int(model_after)  # Continue, handback, end, optional model receipt.
    identity = result["episode_id"]
    meta, rows, _ = journal.read(identity)
    human_rows = [row for row in rows if row["source"] == "human"]
    assert [row["valid_count"] for row in human_rows] == [3, 3, 1]
    assert rows[-1]["end_result"]["owner"] == ("model" if model_after else "human")
    assert rows[-1]["terminated"] and not rows[-1]["bootstrap"]
    assert float(rows[-1]["rewards"][-1]) == float(outcome == "success")
    for row in human_rows:
        evidence = row["human_evidence"]
        start, stop = evidence["start_frame"], evidence["end_frame"]
        np.testing.assert_array_equal(row["measured_qpos_after_steps"], state["qpos"][start + 1:stop + 1])
        np.testing.assert_array_equal(row["next_obs"]["proprio"][0], state["qpos"][stop])
        assert np.all(row["actor_bc_robot"][:, 13] == 0)  # Closure label while the measured gripper stays in contact.
    archive = next((journal.root / identity / "human_raw").rglob("recording.hdf5"))
    assert capture_digest(archive) == capture_digest(state["archive"])

    cfg = OmegaConf.create({
        "contract": CONTRACT,
        "actor": {"model": {"num_action_chunks": 3, "action_dim": 14, "native_actor": ACTOR}},
        "summary": {"chunk_size": 3, "action_dim": 14},
        "training": {"journal_dir": str(journal.root)},
        "accepted_contracts": [meta["contract"]],
        "runner": {"only_eval": False}, "rollout": {"mode": "train"},
        "algorithm": {"gamma": 0.96, "bc_weight": 1.0, "q_weight": 0.0},
    })
    learner = object.__new__(EnactiveRLTActorWorker)
    learner.cfg, learner.ingested, learner.pending_updates = cfg, set(), False
    learner.replay_buffer = TrajectoryReplayBuffer(seed=0, enable_cache=True, cache_size=8, sample_window_size=8)
    try:
        assert learner.ingest_episode(identity) and learner.pending_updates
        assert learner.replay_buffer.size == 1
        batch = learner.replay_buffer.sample(len(rows))
    finally:
        learner.replay_buffer.close()
    assert bool(batch["intervene_flags"].any()) is (outcome == "success")

    # Include the real short terminal window deterministically in both loss calls.
    traj = episode_trajectory(
        human_rows, chunk_size=3, action_dim=14, policy_version=1, contract=CONTRACT,
    )
    td, bc = traj.actions[:, 0], traj.forward_inputs["actor_bc_normalized"][:, 0]
    assert not torch.equal(td[..., 13], bc[..., 13])
    assert not traj.forward_inputs["requested_chunk_mask"].any()
    assert traj.forward_inputs["valid_mask"][-1, 0].tolist() == [True, False, False]
    loss = object.__new__(NativeRLTMaskedLoss)
    loss.cfg, loss.torch_dtype, loss.update_step = cfg, torch.float32, 0
    loss._accelerator_type = None
    loss.worker_timer = lambda *args, **kwargs: nullcontext()
    loss.model = RLTActorCritic(ACTOR, critic_mask_execution=True)
    loss.target_model = deepcopy(loss.model)
    human_batch = {
        **{name: getattr(traj, name)[:, 0] for name in (
            "actions", "intervene_flags", "rewards", "terminations", "truncations", "dones",
        )},
        **{name: {key: value[:, 0] for key, value in getattr(traj, name).items()} for name in (
            "forward_inputs", "curr_obs", "next_obs",
        )},
    }
    critic, critic_metrics = loss.forward_critic(human_batch)
    assert critic_metrics["sampled_human_fraction"] == 1.0
    critic.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in loss.model.q_head.parameters())
    actor_loss, _, metrics = loss.forward_actor(human_batch)
    assert (metrics["bc_human_loss"] > 0) is (outcome == "success")
    assert metrics["policy_mask_ratio"] == 0
    actor_loss.backward()
    actor_gradient = sum(float(p.grad.abs().sum()) for p in loss.model.actor.parameters() if p.grad is not None)
    assert (actor_gradient > 0) is (outcome == "success")
    assert loss._rlt_human_supervision is None


@pytest.mark.parametrize("damage", ["slow", "repeat", "owner"])
def test_unqualified_hdf5_is_retained_and_cannot_inherit_terminal_reward(tmp_path, monkeypatch, damage):
    with in_process_env(tmp_path, monkeypatch, bad_recording=damage) as (env, _, _):
        journal, result = collect(tmp_path, env, "success")
    assert not result["reliable"]
    assert not journal.read(result["episode_id"])[1]
    assert list(journal.root.rglob("recording.hdf5"))


def test_failed_boundary_does_not_restore_policy_authority(tmp_path, monkeypatch):
    with in_process_env(tmp_path, monkeypatch, failed_end=True) as (env, robot, _):
        env.set_ready()
        control(env, "start")
        raw = env.begin_episode()
        env.begin_human_recording(tmp_path / "episode")
        control(env, "takeover")
        with pytest.raises(ValueError, match="closed recording boundary"):
            control(env, "resume")
        assert robot.teaching and not robot.targets
        blocked = env.execute(np.zeros((1, 14)), source="vla", policy_version=1, expected_generation=raw["control_generation"])
        assert blocked["handover"] and len(blocked["actions"]) == 0


def test_mutated_actor_target_or_terminal_proof_cannot_relabel_the_recording(tmp_path, monkeypatch):
    with in_process_env(tmp_path, monkeypatch) as (env, _, _):
        journal, result = collect(tmp_path, env, "success")
    directory = journal.root / result["episode_id"]
    terminal_path = directory / "terminal.pt"
    terminal = torch.load(terminal_path, weights_only=False)
    damaged = deepcopy(terminal)
    damaged["terminal_evidence"]["sensor_received_at"][0] -= 1.0
    torch.save(damaged, terminal_path)
    assert not journal.read(directory.name)[1]
    torch.save(terminal, terminal_path)
    path = sorted(directory.glob("chunk-*.pt"))[0]
    row = torch.load(path, weights_only=False)
    row["actor_bc_robot"][0, 13] = -1.0
    torch.save(row, path)
    with pytest.raises(ValueError, match="no longer matches"):
        journal.read(directory.name)


@pytest.mark.parametrize("scenario", [
    "local_handback", "native_handback", "rpc_handback", "same_generation", "other_episode", "wrong_operation",
    "unknown_code", "transport_error", "post_execution", "post_execution_signal",
])
def test_rtc_commit_supersession_requires_a_matching_human_handback(tmp_path, monkeypatch, scenario):
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTEnvWorker

    phases = {
        "schema": "arx_phased_replay_v1", "replay_scope": "insertion_v1", "replay_stride": 1,
        "vla_rtc_mode": "training_prefix", "rtc_delay": 1,
    }
    warmup = {"schema": "replay_chunks_critic_updates_v1", "min_replay_records": 4, "actor_enable_after_critic_updates": 8}
    cfg = OmegaConf.create({
        "contract": {**CONTRACT, "phased_replay": phases}, "contract_digest": "fixture",
        "summary": {"chunk_size": 3, "action_dim": 14}, "actor": {"model": {"native_actor": ACTOR}},
        "training": {"save_video": False}, "runner": {"logger": {"log_path": str(tmp_path)}},
        "rollout": {"mode": "train"},
    })
    with in_process_env(tmp_path, monkeypatch, phased_replay=phases, vla_warmup=warmup) as (env, robot, _):
        worker = object.__new__(EnactiveRLTEnvWorker)
        worker.cfg, worker.environment, worker.execution_versions = cfg, env, []
        worker.journal = EpisodeJournal(tmp_path / "journal")
        commit, execute, request, finish = env.commit_prefix, env.execute, env.client.request, env.finish_episode
        predictions, rejected_generations, superseded = [], [], []

        def handback():
            control(env, "takeover")
            control(env, "resume")

        def perform_commit(actions, *, expected_generation=None):
            if scenario == "local_handback" and env.steps == 6:
                assert expected_generation == env._observation["control_generation"]
                rejected_generations.append(expected_generation)
                handback()
            try:
                return commit(actions, expected_generation=expected_generation)
            except RTCPrefixSuperseded as error:
                superseded.append(error)
                raise

        def perform_request(operation, **body):
            if operation != "commit_prefix" or env.steps != 6 or scenario not in {
                "rpc_handback", "native_handback", "same_generation", "other_episode", "wrong_operation",
                "unknown_code", "transport_error",
            }:
                return request(operation, **body)
            generation = body["control_generation"]
            rejected_generations.append(generation)
            assert generation == env._observation["control_generation"]
            if scenario != "same_generation":
                handback()
                if scenario == "native_handback":
                    return request(operation, **body)
                with pytest.raises(RLTControlSuperseded):
                    request(operation, **body)
            if scenario == "transport_error":
                raise TimeoutError("control_superseded")
            raise ArxRLTRequestError(
                "execute" if scenario == "wrong_operation" else operation, 409, "fixture supersession",
                "request_rejected" if scenario == "unknown_code" else RLTControlSuperseded.code,
            )

        def perform_execute(*args, **kwargs):
            previous_steps = env.steps
            receipt = execute(*args, **kwargs)
            if env.steps == 3 and not env.stage2_segment_id:
                control(env, "stage2_start")
            if scenario in {"post_execution", "post_execution_signal"} and previous_steps == 6:
                handback()
                if scenario == "post_execution_signal":
                    raise RTCPrefixSuperseded("fixture late failure")
                raise ArxRLTRequestError("commit_prefix", 409, "fixture late failure", RLTControlSuperseded.code)
            if env.steps == 9:
                control(env, "success")
            return receipt

        def finish_episode(reason):
            result = finish(reason)
            if reason == "execution_error":
                control(env, "discard")
            return result

        async def infer(raw, kind, *args):
            if kind != "rtc_vla":
                return feature_reply(raw)
            step = round(float(raw["proprio_state"][0]) * 100)
            predictions.append((step, raw["control_generation"], raw["rtc_action_prefix"] is None))
            actions = np.broadcast_to(np.arange(step + 1, step + 6)[:, None] / 100, (5, 14))
            return {"full_physical": actions.astype(np.float32), "policy_version": 1}

        env.commit_prefix, env.execute = perform_commit, perform_execute
        env.client.request, env.finish_episode = perform_request, finish_episode
        if scenario == "other_episode":
            wait_for_control = env.wait_for_model_control

            def wrong_episode(raw):
                observation = wait_for_control(raw)
                return {**observation, "episode_id": raw["episode_id"] + 1} if superseded else observation

            env.wait_for_model_control = wrong_episode
        worker._infer = infer
        env.set_ready()
        control(env, "start")
        channel = SimpleNamespace(put=lambda *args, **kwargs: None)
        result = asyncio.run(asyncio.wait_for(worker.collect(channel, channel), timeout=8))

        if scenario in {"local_handback", "native_handback", "rpc_handback"}:
            rejection, = superseded
            if scenario == "rpc_handback":
                assert isinstance(rejection.__cause__, ArxRLTRequestError)
            else:
                assert isinstance(rejection, RLTControlSuperseded)
                if scenario == "native_handback":
                    assert isinstance(rejection.__cause__, RLTControlSuperseded)
            old_generation, = rejected_generations
            assert result["outcome"] == "success" and result["reliable"]
            assert predictions[-1] == (6, old_generation + 2, True)
            assert [round(target[0] * 100) for target, _ in robot.targets] == list(range(1, 10))
        else:
            assert len(superseded) == int(scenario in {"same_generation", "other_episode"})
            assert result["outcome"] == "discard" and not result["reliable"]
            assert len(robot.targets) == (7 if scenario.startswith("post_execution") else 6)


@pytest.mark.parametrize("continuous_warmup", [False, True], ids=["actor-ready", "continuous-warmup"])
def test_insertion_takeover_seals_label_and_archives_after_retreat(tmp_path, monkeypatch, continuous_warmup):
    from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer

    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker, EnactiveRLTEnvWorker

    phases = {
        "schema": "arx_phased_replay_v1", "replay_scope": "insertion_v1", "replay_stride": 2,
        "vla_rtc_mode": "training_prefix", "rtc_delay": 1,
    }
    warmup = {
        "schema": "replay_chunks_critic_updates_v1",
        "min_replay_records": 4, "actor_enable_after_critic_updates": 8,
    } if continuous_warmup else None
    cfg = OmegaConf.create({
        "contract": {**CONTRACT, "phased_replay": phases}, "contract_digest": "fixture",
        "accepted_contracts": ["fixture"], "summary": {"chunk_size": 3, "action_dim": 14},
        "actor": {"model": {"native_actor": ACTOR}},
        "training": {"journal_dir": str(tmp_path / "journal"), "save_video": False},
        "runner": {"logger": {"log_path": str(tmp_path)}, "only_eval": False},
        "rollout": {"mode": "train"},
    })
    with in_process_env(
        tmp_path, monkeypatch, phased_replay=phases, vla_warmup=warmup, max_episode_steps=9,
    ) as (env, robot, recorder):
        worker = object.__new__(EnactiveRLTEnvWorker)
        worker.cfg, worker.environment, worker.execution_versions = cfg, env, []
        worker.journal = EpisodeJournal(cfg.training.journal_dir)
        execute, wait_for_model_control = env.execute, env.wait_for_model_control
        labeled = False
        rtc_prefixes = []

        def execute_with_insertion_start(*args, **kwargs):
            receipt = execute(*args, **kwargs)
            if env.steps == 3 and not env.stage2_segment_id:
                control(env, "stage2_start")
            return receipt

        def handback_then_label(raw):
            nonlocal labeled
            if env.stage2_active and not labeled:
                assert env.steps == 3
                control(env, "takeover")
                env._human._last_heartbeat = 0
                env._human.heartbeat()
                control(env, "resume")
                control(env, "stage2_success")
                labeled = True
            return wait_for_model_control(raw)

        async def infer(raw, kind, *args):
            if kind == "human_features":
                assert not env.lease_claimed
                assert raw["source_sample_ids"]
            if kind == "rtc_vla":
                prefix = raw["rtc_action_prefix"]
                rtc_prefixes.append(None if prefix is None else prefix[:, 0].tolist())
                if labeled:
                    identity, = worker.journal.pending()
                    sealed_path = worker.journal.root / identity / "insertion-outcome.pt"
                    assert sealed_path.is_file(), "Seal the human insertion before the next RTC inference"
                    sealed = torch.load(sealed_path, weights_only=True)
                    assert env.stage2_outcome == sealed["outcome"] == "success"
                    assert sealed["ending"]["owner"] == "human" and env.lease_claimed
                    assert "status" not in recorder["calls"] and not recorder["archive"].exists()
                step = round(float(raw["proprio_state"][0]) * 100)
                plans = np.broadcast_to(np.arange(step + 1, step + 6)[:, None] / 100, (5, 14))
                return {"full_physical": plans.astype(np.float32), "policy_version": 1}
            return feature_reply(raw)

        env.execute, env.wait_for_model_control, worker._infer = execute_with_insertion_start, handback_then_label, infer
        env.set_ready()
        control(env, "start")
        channel = SimpleNamespace(put=lambda *args, **kwargs: None)

        async def collect_with_deadline():
            task = asyncio.create_task(worker.collect(channel, channel))
            try:
                return await asyncio.wait_for(asyncio.shield(task), timeout=8)
            except asyncio.TimeoutError:
                faulthandler.dump_traceback()
                pytest.fail(f"ARX collection stalled in {env._status['phase']}: {env._status.get('message')}")
            finally:
                if not task.done():
                    await asyncio.to_thread(env.close)
                    await asyncio.wait_for(task, timeout=5)

        result = asyncio.run(collect_with_deadline())
        assert labeled and result["outcome"] == "success" and result["reliable"]
        assert result["human_chunks"] == 3
        assert [round(target[0] * 100) for target, _ in robot.targets] == list(range(1, 10))
        assert rtc_prefixes[:2] == [None, None]
        assert rtc_prefixes[2] == pytest.approx([0.07])
        assert recorder["calls"] == ["start", "heartbeat", "end", "status"]
        assert recorder["commands_at_archive"] == 9 and not env.lease_claimed
        resume = recorder["wire_calls"].index("resume")
        segment_end = recorder["wire_calls"].index("segment_end")
        assert "execute" not in recorder["wire_calls"][resume:segment_end]
        assert "release" not in recorder["wire_calls"][:segment_end]
        assert "execute" in recorder["wire_calls"][segment_end + 1:recorder["wire_calls"].index("release")]

    identity = result["episode_id"]
    directory = worker.journal.root / identity
    assert not worker.journal.pending()
    _, rows, label = worker.journal.read(identity)
    assert label == {"outcome": "success", "reliable": True}
    assert [row["source"] for row in rows] == ["human"] * 3
    assert rows[-1]["end_result"]["event"]["kind"] == "stage2_success"
    assert rows[-1]["next_obs"]["proprio"][0].tolist() == recorder["qpos"][-1].tolist()
    archive = next((directory / "human_raw").rglob("recording.hdf5"))
    assert capture_digest(archive) == capture_digest(recorder["archive"])

    learner = object.__new__(EnactiveRLTActorWorker)
    learner.cfg, learner.ingested, learner.pending_updates = cfg, set(), False
    replay = TrajectoryReplayBuffer(seed=0, enable_cache=True, cache_size=2, sample_window_size=2)
    learner.replay_buffer = replay
    captured, add = [], replay.add_trajectories

    def add_trajectories(trajectories):
        add(trajectories)
        captured.extend(trajectories)

    monkeypatch.setattr(replay, "add_trajectories", add_trajectories)
    try:
        assert learner.ingest_episode(identity) and learner.pending_updates
        assert replay.size == 1
        trajectory, = captured
        assert trajectory.forward_inputs["source_human"].all()
        assert trajectory.forward_inputs["valid_mask"][:, 0].tolist() == [[True] * 3, [True] * 3, [True, False, False]]
        assert trajectory.terminations.flatten().tolist() == [False, False, True]
        assert trajectory.rewards[:, 0].tolist() == [[0.0] * 3, [0.0] * 3, [1.0, 0.0, 0.0]]
        assert not trajectory.forward_inputs["bootstrap"][-1].any()
    finally:
        replay.close()
