"""Single learner-owned W&B run with matching local per-update evidence."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch


def scalar_metrics(values):
    result = {}
    for key, value in values.items():
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                continue
            value = value.detach().cpu().item()
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            result[key] = number
    return result


class RLTTracking:
    def __init__(self, cfg):
        self.root = Path(cfg.runner.logger.log_path)
        self.root.mkdir(parents=True, exist_ok=True)
        self.run = None
        self.url = None
        self.labeled = self.successes = 0
        settings = cfg.training.get("wandb") or {}
        if settings.get("enabled", False):
            import wandb

            # Do not upload full Hydra config, machine paths, images, replay or credentials.
            self.run = wandb.init(
                project=settings["project"],
                entity=settings.get("entity") or None,
                name=settings.get("name") or self.root.name,
                dir=str(self.root),
                mode="online",
                config={
                    "algorithm": "rlt_ac",
                    **(
                        {"schedule": "rlinf", "updates_per_transition_cycle": int(cfg.algorithm.update_epoch)}
                        if cfg.training.get("schedule") == "rlinf"
                        else {
                            "critic_updates_per_episode": int(cfg.algorithm.update_epoch),
                            "actor_updates_per_episode": int(cfg.algorithm.update_epoch)
                            // int(cfg.algorithm.critic_actor_ratio),
                        }
                    ),
                    "lr": float(cfg.algorithm.lr),
                    "gamma": float(cfg.algorithm.gamma),
                    "bc_weight": float(cfg.algorithm.bc_weight),
                    "q_weight": float(cfg.algorithm.q_weight),
                    "reference_dropout": float(cfg.algorithm.reference_dropout_prob),
                    "chunk_size": int(cfg.summary.chunk_size),
                    "compute_precision": str(cfg.model.compute_precision),
                    "parameter_precision": str(cfg.model.parameter_precision),
                    "contract_digest": str(cfg.contract_digest),
                    "resume": bool(cfg.training.get("resume_dir")),
                    "fixture": cfg.env.train.mode == "mock",
                },
                settings=wandb.Settings(init_timeout=45, disable_code=True),
            )
            self.url = self.run.url
            self.run.define_metric("train/critic_updates")
            self.run.define_metric("*", step_metric="train/critic_updates")
            self.run.summary["interpretation"] = "Training metrics do not establish task success improvement."
        (self.root / "tracking.json").write_text(
            json.dumps(
                {
                    "enabled": self.run is not None,
                    "url": self.url,
                    "project": settings.get("project"),
                    "resume_source": cfg.training.get("resume_dir"),
                },
                indent=2,
            )
            + "\n"
        )

    def _log(self, payload):
        values = scalar_metrics(payload)
        with (self.root / "training_updates.jsonl").open("a") as stream:
            stream.write(json.dumps(values, allow_nan=False) + "\n")
        if self.run is not None:
            self.run.log(values)

    def update(self, metrics, *, critic_updates, actor_updates):
        self._log({**metrics, "train/critic_updates": critic_updates, "train/actor_updates": actor_updates})

    def schedule(self, metrics, *, critic_updates):
        """Keep planner calls (including zero updates) separate from optimizer rows."""
        values = scalar_metrics({**metrics, "train/critic_updates_after_call": critic_updates})
        with (self.root / "schedule_updates.jsonl").open("a") as stream:
            stream.write(json.dumps(values, allow_nan=False) + "\n")
        if self.run is not None:
            self.run.log({**values, "train/critic_updates": critic_updates})

    def episode(self, episode, status):
        outcome = episode.get("outcome")
        reliable = episode.get("reliable", True)
        if outcome in {"success", "failure"} and reliable and episode.get("chunks", 0) > 0:
            self.labeled += 1
            self.successes += int(outcome == "success")
        self._log(
            {
                "train/critic_updates": status["critic_updates"],
                "train/actor_updates": status["actor_updates"],
                "episode/success": int(outcome == "success"),
                "episode/failure": int(outcome == "failure"),
                "episode/discard": int(outcome == "discard"),
                "episode/reliable": int(reliable),
                "episode/chunks": episode.get("chunks", 0),
                "episode/labeled_this_run": self.labeled,
                "episode/successes_this_run": self.successes,
                **(
                    {"replay/trajectories": status["replay_trajectories"]}
                    if status.get("replay_unit") == "requested_chunk"
                    else {"replay/episodes": status["replay_episodes"]}
                ),
                "replay/chunks": status["replay_size"],
            }
        )
        if self.run is not None and self.labeled:
            self.run.summary["success_rate_this_run"] = self.successes / self.labeled

    def admission(self, report, status):
        values = {
            "guard/passed": float(report["passed"]),
            "guard/training_paused": float(status["training_paused"]),
            "train/candidate_policy_version": status["candidate_policy_version"],
            "train/accepted_policy_version": status["accepted_policy_version"],
            "train/critic_updates": status["critic_updates"],
            "train/actor_updates": status["actor_updates"],
        }
        for name, dataset in report["datasets"].items():
            for metric in (
                "joint_mae_rad",
                "joint_max_error_rad",
                "gripper_mae_m",
                "second_diff_ratio",
                "reference_response_gain",
            ):
                values[f"guard/{name}/{metric}"] = dataset["metrics"][metric]
            for group, metrics in dataset["groups"].items():
                for key, value in metrics.items():
                    values[f"guard/{name}/{group}/{key}"] = value
        self._log(values)

    def close(self):
        if self.run is not None:
            self.run.finish()
