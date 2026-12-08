"""Synchronous three-worker RLT orchestration on the shared RLinf scheduler."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from omegaconf import OmegaConf
import torch
from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.scheduler import Channel, Cluster
from rlinf.utils.placement import HybridComponentPlacement

from enactive.training.rl.common.rlt_journal import EpisodeJournal, atomic_torch_save
from enactive.training.rl.rlinf.rlt_workers import (
    EnactiveRLTActorWorker,
    EnactiveRLTRolloutWorker,
    EnactiveRLTEnvWorker,
)


class EnactiveRLTRunner(EmbodiedRunner):
    """Retain upstream synchronization; run complete environment episodes per round."""

    def __init__(self, cfg, actor, rollout, env):
        # Environment workers own episode boundaries; RLT has no advantage pass.
        self.cfg, self.actor, self.rollout, self.env = cfg, actor, rollout, env
        if cfg.training.get("resume_dir"):
            EpisodeJournal(cfg.training.journal_dir, create=False)
        self.output = Path(cfg.runner.logger.log_path)
        self.output.mkdir(parents=True, exist_ok=True)
        self.requests = Channel.create("RLTObservations")
        self.responses = Channel.create("RLTActions")
        self.rounds = 0

    def update_rollout_weights(self):
        super().update_rollout_weights()
        from enactive.training.rl.common.rlt_assets import verify_actor_sync

        expected = self.actor.sync_report().wait()[0]
        actual = self.rollout.sync_report().wait()[0]
        verify_actor_sync(expected, actual)
        self.synced_policy_version = actual["version"]
        with (self.output / "actor_sync.jsonl").open("a") as stream:
            stream.write(json.dumps({**actual, "verified": True}) + "\n")

    def _train_and_admit(self, identity):
        self._wait_workers(self.actor.run_training())
        if self.actor.status().wait()[0].get("candidate_pending"):
            # Durable full learner state exists before evaluating or synchronizing.
            self._save_checkpoint(suffix=f"-candidate-{identity}")
            self._wait_workers(self.actor.admit_candidate())

    def init_workers(self):
        env = self.env.init_worker()
        rollout = self.rollout.init_worker()
        env_state, rollout_state = env.wait()[0], rollout.wait()[0]
        self.actor.init_worker().wait()
        if env_state["contract"] != rollout_state["contract"]:
            raise ValueError("Worker contracts differ")
        resume = self.cfg.training.get("resume_dir")
        if resume:
            resume = Path(resume)
            if not (resume / "complete").exists():
                raise ValueError("Cannot resume an incomplete three-worker snapshot")
            state = torch.load(resume / "runner.pt", map_location="cpu", weights_only=False)
            if state["contract"] not in self.cfg.accepted_contracts:
                raise ValueError("Runner snapshot contract differs")
            rounds = state["rounds"]
            if type(rounds) is not int or rounds < 0:
                raise ValueError("Runner snapshot rounds must be a nonnegative integer")
            self.rounds = rounds
            self.actor.load_state(str(resume / "actor")).wait()
            self.rollout.load_state(str(resume)).wait()
            self.env.load_state(str(resume)).wait()
            if self.actor.status().wait()[0].get("candidate_pending"):
                self._wait_workers(self.actor.admit_candidate())
        self.update_rollout_weights()
        if not resume and (self.cfg.training.get("actor_init_dir") or self.cfg.training.get("component_init_dir")):
            verified = self.rollout.verify_initialization().wait()[0]
            (self.output / "actor_initialization.json").write_text(json.dumps(verified, indent=2))
        actor_state = self.actor.status().wait()[0]
        if actor_state["episodes"] != self.rounds:
            raise ValueError("Runner snapshot rounds differ from the actor's processed episode count")
        if len({env_state["pid"], rollout_state["pid"], actor_state["pid"]}) != 3:
            raise RuntimeError("RLT requires three distinct worker processes")
        (self.output / "workers.json").write_text(
            json.dumps({"env": env_state, "rollout": rollout_state, "actor": actor_state}, indent=2)
        )

    def _wait_workers(self, handle):
        import ray

        while not handle.done():
            heartbeats = [
                rank.worker.heartbeat.remote()
                for group in (self.env, self.rollout, self.actor)
                for rank in group.worker_info_list
            ]
            try:
                states = ray.get(heartbeats, timeout=15)
                if any(state["contract"] != self.cfg.contract_digest for state in states):
                    raise RuntimeError("Worker contract changed")
            except Exception as error:
                raise RuntimeError("RLT worker heartbeat failed; stopping the robot session") from error
            time.sleep(0.2)
        return handle.wait()

    def _save_checkpoint(self, suffix=""):
        destination = self.output / "checkpoints" / f"round-{self.rounds:06d}{suffix}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=destination.name + ".incomplete-", dir=destination.parent))
        self.actor.save_state(str(staging / "actor")).wait()
        self.rollout.save_state(str(staging)).wait()
        self.env.save_state(str(staging)).wait()
        atomic_torch_save(
            {
                "contract": self.cfg.contract_digest,
                "rounds": self.rounds,
                "journal_dir": self.cfg.training.journal_dir,
                "contract_payload": OmegaConf.to_container(self.cfg.contract, resolve=True),
                "accepted_contracts": list(self.cfg.accepted_contracts),
            },
            staging / "runner.pt",
        )
        (staging / "complete").write_text("three-worker-rlt-v2\n")
        os.rename(staging, destination)
        keep_last = self.cfg.training.get("checkpoint_keep_last", 0)
        if keep_last:
            from enactive.training.rl.common.rlt_retention import prune_checkpoints

            prune_checkpoints(destination.parent, keep_last=keep_last)
        return str(destination)

    def _ingest_episode(self, identity):
        previous_rounds = self.rounds
        self.env.complete_episode(identity).wait()
        added = self.actor.ingest_episode(identity).wait()[0]
        self.rounds = self.actor.status().wait()[0]["episodes"]
        scheduled_round = (
            self.cfg.get("training", {}).get("schedule", "episode") == "rlinf" and self.rounds != previous_rounds
        )
        if (added or scheduled_round) and self.cfg.rollout.mode == "train" and not self.cfg.runner.only_eval:
            self._train_and_admit(identity)
        if self.rounds == previous_rounds:
            return None
        self.update_rollout_weights()
        return self._save_checkpoint()

    def run(self):
        limit = self.cfg.summary.max_episodes
        resume = self.cfg.training.get("resume_dir")
        latest = resume
        try:
            self.init_workers()
            if self.cfg.rollout.mode == "observe":
                result = self.env.observe(self.requests, self.responses)
                generation = self.rollout.generate(self.requests, self.responses)
                observed = self._wait_workers(result)[0]
                rollout_status = generation.wait()[0]
                return self._result({"mode": "observe", **observed, "rollout": rollout_status})
            if not latest and self.cfg.rollout.mode == "train" and not self.cfg.runner.only_eval:
                latest = self._save_checkpoint()
            # Recover finalized-but-not-checkpointed episodes without double updates.
            journal = EpisodeJournal(self.cfg.training.journal_dir, create=not resume)
            for identity in journal.finalized():
                latest = self._ingest_episode(identity) or latest
            while limit < 0 or self.rounds < limit:
                learner = self.actor.status().wait()[0]
                if self.cfg.training.get("vla_warmup") is not None:
                    learner = {**learner, "policy_synced": learner["policy_version"] == self.synced_policy_version}
                self.env.set_ready(learner).wait()
                generation = self.rollout.generate(self.requests, self.responses)
                collection = self.env.collect(self.requests, self.responses)
                episode = self._wait_workers(collection)[0]
                rollout_status = generation.wait()[0]
                if episode.get("closed"):
                    break
                latest = self._ingest_episode(episode["episode_id"]) or latest
                self.actor.record_episode(episode).wait()
                with (self.output / "metrics.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(
                            {
                                "episode": episode,
                                "checkpoint": latest,
                                "rollout": rollout_status,
                                **self.actor.status().wait()[0],
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
            result = {**self.env.status().wait()[0], **self.actor.status().wait()[0], "checkpoint": latest}
            if self.cfg.training.get("export_policy", True) and result["critic_updates"] > 0:
                result["policy"] = self.rollout.export_policy(str(self.output / "policy")).wait()[0]
            return self._result(result)
        finally:
            import ray

            for worker in (self.env, self.rollout, self.actor):
                if not ray.is_initialized():
                    break
                for rank in worker.worker_info_list:
                    try:
                        ray.get(rank.worker.stop.remote(), timeout=10)
                    except Exception:  # noqa: BLE001 - release the remaining owned ranks
                        import logging

                        logging.exception("Failed to stop RLT worker")

    def _result(self, result):
        result.update(fixture=self.cfg.env.train.mode == "mock", contract=self.cfg.contract_digest)
        (self.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return result


def run_rlt(cfg):
    cfg = OmegaConf.create(cfg) if isinstance(cfg, dict) else cfg
    if cfg.training.get("resume_dir"):
        EpisodeJournal(cfg.training.journal_dir, create=False)
    cluster = Cluster(cluster_cfg=cfg.cluster, distributed_log_dir=None)
    placement = HybridComponentPlacement(cfg, cluster)
    groups = {}
    try:
        for name, worker in (
            ("env", EnactiveRLTEnvWorker),
            ("rollout", EnactiveRLTRolloutWorker),
            ("actor", EnactiveRLTActorWorker),
        ):
            groups[name] = worker.create_group(cfg).launch(
                cluster, name=cfg[name].group_name, placement_strategy=placement.get_strategy(name)
            )
        return EnactiveRLTRunner(cfg, **groups).run()
    finally:
        import ray

        for group in groups.values():
            if not ray.is_initialized():
                break
            for rank in group.worker_info_list:
                try:
                    ray.kill(rank.worker, no_restart=True)
                except Exception:  # noqa: BLE001 - other ranks still need cleanup
                    import logging

                    logging.exception("Failed to close RLT rank")
        ray.shutdown()
