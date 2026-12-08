"""Chunked environment worker adapters (UE, Habitat) for Enactive RLinf runtime."""

from __future__ import annotations

import asyncio
import gc
from collections import defaultdict
from typing import Any

import numpy as np
import torch

from rlinf.data.schema.embodied_types import (
    ChunkStepResult,
    EnvOutput,
    PolicyOutput,
    Trajectory,
)
from rlinf.data.schema.embodied_trajectory_builder import EmbodiedTrajectoryBuilder
from rlinf.scheduler import Worker
from rlinf.workers.env.env_worker import EnvWorker
from enactive.training.rl.common.audit import RLAuditLogger


from enactive.training.rl.rlinf.losses import (
    ENACTIVE_ROLLOUT_CONTROL_KEY,
    _get_worker_audit_logger,
    _record_worker_audit,
    _safe_worker_log_info,
)


class _ChunkedTrajectoryBuilder(EmbodiedTrajectoryBuilder):
    """Apply group invalidation over the collected chunks before RLinf splits by slot."""

    def __init__(self, *, max_episode_length: int) -> None:
        super().__init__(max_episode_length=max_episode_length)
        self._rollout_groups: list[list[str]] = []
        self._invalid_rollout_groups: set[str] = set()

    def record_action_mask(self, infos: dict[str, Any]) -> None:
        action_mask = infos.get("action_valid_mask")
        if action_mask is None:
            return
        if not self.forward_inputs:
            raise RuntimeError("cannot attach action mask before rollout inputs")
        self.forward_inputs[-1]["action_valid_mask"] = action_mask.to(dtype=torch.bool).cpu().contiguous()
        if (group_keys := infos.get("rollout_group_keys")) is not None:
            self._rollout_groups.append(group_keys)
            self._invalid_rollout_groups.update(infos.get("invalid_rollout_group_keys", ()))

    def to_trajectory(self) -> Trajectory:
        trajectory = super().to_trajectory()
        if self._invalid_rollout_groups:
            invalid = torch.tensor(
                [[key in self._invalid_rollout_groups for key in groups] for groups in self._rollout_groups],
                dtype=torch.bool,
            )
            trajectory.forward_inputs["action_valid_mask"][invalid] = False
            trajectory.rewards[invalid] = 0
        return trajectory

    def clear(self) -> None:
        super().clear()
        self._rollout_groups.clear()
        self._invalid_rollout_groups.clear()


class EnactiveChunkedEnvWorker(EnvWorker):
    """Run Enactive chunked continuous-action environments through RLinf."""

    env_label = "chunked"

    def _send_observation(self, channel, payload, *, stage_id=0, mode="train"):
        self.send_to(group_name=self.cfg.rollout.group_name, channel=channel, data=payload,
                     split_fn=self._obs_split_fn,
                     tag="train_rollout_results" if mode == "train" else "rollout_results",
                     route_key=stage_id, decoupled_mode=False)

    def _receive_policy_output(self, channel, *, stage_id, mode="train"):
        return self.recv_from(group_name=self.cfg.rollout.group_name, channel=channel,
                              tag=f"{mode}_rollout_results", route_key=stage_id,
                              batch_size=self.train_batch_size if mode == "train" else self.eval_batch_size,
                              merge_fn=PolicyOutput.merge, infer_batch_size_fn=self._infer_rollout_batch_size,
                              decoupled_mode=False)


    def _env_class(self) -> Any:
        raise NotImplementedError

    def _setup_enactive_envs(self, env_cfg, num_envs_per_stage: int):
        env_cls = self._env_class()
        envs = []
        for stage_id in range(self.stage_num):
            env = env_cls(
                cfg=env_cfg,
                num_envs=num_envs_per_stage,
                seed_offset=self._rank * self.stage_num + stage_id,
                total_num_processes=self._world_size * self.stage_num,
                worker_info=getattr(self, "worker_info", None),
            )
            envs.append(env)
        return envs

    def init_worker(self):
        self.broadcast(
            True,
            groups=[(self._group_name, list(range(self._world_size)))],
        )
        if not self.only_eval:
            self.env_list = self._setup_enactive_envs(
                self.cfg.env.train, self.train_num_envs_per_stage
            )
        if self.enable_eval:
            self.eval_env_list = self._setup_enactive_envs(
                self.cfg.env.eval, self.eval_num_envs_per_stage
            )
        self._init_env()

    def stop(self):
        self.should_stop = True
        self._close_envs()

    def _close_envs(self) -> None:
        if getattr(self, "_enactive_envs_closed", False):
            return
        self._enactive_envs_closed = True
        for env in list(getattr(self, "env_list", [])) + list(
            getattr(self, "eval_env_list", [])
        ):
            if hasattr(env, "close"):
                env.close()

    @staticmethod
    def _step_env(env, actions):
        obs_list, rewards, terminations, truncations, infos_list = env.chunk_step(
            _actions_to_chunk_payload(actions)
        )
        obs = obs_list[-1]
        infos = infos_list[-1]
        dones = torch.logical_or(terminations, truncations)
        output = EnvOutput(
            obs=obs,
            final_obs=infos.get("final_observation"),
            rewards=rewards,
            env_infos=infos,
            dones=dones,
            terminations=terminations,
            truncations=truncations,
            intervene_actions=None,
            intervene_flags=None,
        )
        if _has_episode_metric_events(infos):
            episode_done = torch.as_tensor(infos["_final_info"], dtype=torch.bool)
            episode_done = episode_done.reshape(dones.shape[0], -1).any(dim=1)
        elif not _env_auto_reset(env) and isinstance(infos.get("episode"), dict):
            return output, {
                key: value.cpu() if hasattr(value, "cpu") else value
                for key, value in infos["episode"].items()
            }
        else:
            episode_done = dones.any(dim=1)
        if not episode_done.any():
            return output, {}
        episode = (infos.get("final_info") or {}).get("episode", {})
        return output, {key: value[episode_done].cpu() for key, value in episode.items()}

    @staticmethod
    def _env_rollout_window_complete(env: Any) -> bool:
        checker = getattr(env, "rollout_window_complete", None)
        if checker is None:
            checker = getattr(env, "rollout_update_complete", None)
        if checker is None:
            return False
        return bool(checker())

    def _all_rollout_windows_complete(self) -> bool:
        envs = list(getattr(self, "env_list", []))
        if not envs:
            return False
        return all(self._env_rollout_window_complete(env) for env in envs)

    def env_interact_step(self, chunk_actions: torch.Tensor, stage_id: int):
        _post_env_debug_status(
            self.env_list[stage_id],
            "collecting_rollouts",
            "collecting rollout data",
        )
        output, env_info = self._step_env(
            self.env_list[stage_id],
            chunk_actions,
        )
        self.trajectory_builders[stage_id].record_action_mask(output.env_infos or {})
        return output, env_info

    def env_evaluate_step(self, raw_actions: torch.Tensor, stage_id: int):
        return self._step_env(self.eval_env_list[stage_id], raw_actions)

    def compute_bootstrap_rewards(
        self,
        env_output: EnvOutput,
        bootstrap_values: torch.Tensor | None,
        reward_model_output: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Fold the final value into the executed timeout reward before GAE cuts the episode."""
        algorithm = self.cfg.algorithm
        if algorithm.get("adv_type") != "gae" or algorithm.get("bootstrap_type", "standard") != "standard":
            return super().compute_bootstrap_rewards(env_output, bootstrap_values, reward_model_output)

        rewards = super().compute_bootstrap_rewards(env_output, None, reward_model_output)
        if (
            rewards is None
            or bootstrap_values is None
            or env_output.final_obs is None
            or not self.cfg.env.train.auto_reset
            or env_output.truncations is None
        ):
            return rewards

        timeouts = env_output.truncations
        if env_output.terminations is not None:
            timeouts = timeouts & ~env_output.terminations.any(dim=1, keepdim=True)
        infos = env_output.env_infos or {}
        if (action_mask := infos.get("action_valid_mask")) is not None:
            timeouts = timeouts & action_mask.to(device=timeouts.device, dtype=torch.bool)
        if (final_mask := infos.get("_final_observation")) is not None:
            final_slots = torch.as_tensor(final_mask, device=timeouts.device, dtype=torch.bool)
            timeouts = timeouts & final_slots.reshape(timeouts.shape[0], -1).any(dim=1, keepdim=True)
        slots, offsets = timeouts.nonzero(as_tuple=True)
        rewards[slots, offsets] += (algorithm.gamma * bootstrap_values.reshape(-1)[slots]).to(rewards)
        return rewards

    def _all_eval_rollout_windows_complete(self) -> bool:
        envs = list(getattr(self, "eval_env_list", []))
        if not envs:
            return False
        return all(self._env_rollout_window_complete(env) for env in envs)

    def _send_eval_env_batch(
        self,
        rollout_channel,
        env_output: EnvOutput,
        *,
        stage_id: int = 0,
        rollout_complete: bool = False,
        reason: str = "",
        epoch: int = -1,
        chunk_count: int = -1,
    ) -> None:
        env_batch = env_output.to_dict()
        payload = {
            "obs": env_batch["obs"],
            "final_obs": env_batch["final_obs"],
        }
        if rollout_complete:
            payload[ENACTIVE_ROLLOUT_CONTROL_KEY] = self._build_rollout_control(
                complete=True,
                reason=reason or "eval_assignments_done",
                epoch=epoch,
                chunk_count=chunk_count,
            )
        self._send_observation(rollout_channel, payload, mode="eval", stage_id=stage_id)

    def evaluate(self, input_channel, rollout_channel):
        eval_metrics = defaultdict(list)
        stop_eval = False
        eval_epochs = self.cfg.algorithm.eval_rollout_epoch

        for eval_rollout_epoch in range(eval_epochs):
            if stop_eval:
                break
            if not self.cfg.env.eval.auto_reset or eval_rollout_epoch == 0:
                for stage_id in range(self.stage_num):
                    self.eval_env_list[stage_id].is_start = True
                    self.eval_prev_done[stage_id] = torch.zeros(
                        self.eval_num_envs_per_stage,
                        dtype=torch.bool,
                    )
                    extracted_obs, infos = self.eval_env_list[stage_id].reset()
                    env_output = EnvOutput(
                        obs=extracted_obs,
                        final_obs=(
                            infos["final_observation"]
                            if "final_observation" in infos
                            else None
                        ),
                    )
                    env_batch = env_output.to_dict()
                    self._send_observation(
                        rollout_channel,
                        {
                            "obs": env_batch["obs"],
                            "final_obs": env_batch["final_obs"],
                        },
                        mode="eval", stage_id=stage_id,
                    )

            for eval_step in range(self.n_eval_chunk_steps):
                last_chunk = eval_step + 1 == self.n_eval_chunk_steps
                has_next_chunk = not last_chunk or eval_rollout_epoch + 1 < eval_epochs
                for stage_id in range(self.stage_num):
                    raw_chunk_actions = self._receive_policy_output(input_channel, stage_id=stage_id, mode="eval").actions
                    env_output, env_info = self.env_evaluate_step(
                        raw_chunk_actions,
                        stage_id,
                    )

                    for key, value in env_info.items():
                        eval_metrics[key].append(value)

                    if has_next_chunk and self._all_eval_rollout_windows_complete():
                        status = [
                            env.rollout_update_status()
                            for env in getattr(self, "eval_env_list", [])
                            if hasattr(env, "rollout_update_status")
                        ]
                        self._audit_record(
                            "eval_rollout_early_stop",
                            epoch=int(eval_rollout_epoch),
                            chunk_count=int(eval_step + 1),
                            stage_id=int(stage_id),
                            rollout_update_status=status,
                        )
                        _safe_worker_log_info(
                            self,
                            "[Enactive RL] eval completed all rollout assignments "
                            f"rank={int(getattr(self, '_rank', 0))} "
                            f"epoch={int(eval_rollout_epoch)} "
                            f"chunk={int(eval_step + 1)} "
                            f"stage={int(stage_id)}",
                        )
                        self._send_eval_env_batch(
                            rollout_channel,
                            env_output,
                            stage_id=stage_id,
                            rollout_complete=True,
                            reason="all_eval_assignments_done",
                            epoch=eval_rollout_epoch,
                            chunk_count=eval_step + 1,
                        )
                        stop_eval = True
                        break

                    if not has_next_chunk or (last_chunk and not self.cfg.env.eval.auto_reset):
                        continue
                    self._send_eval_env_batch(
                        rollout_channel,
                        env_output,
                        stage_id=stage_id,
                    )

                if stop_eval:
                    break

            self.finish_rollout(mode="eval")
        for stage_id in range(self.stage_num):
            if self.eval_enable_offload:
                self.eval_env_list[stage_id].offload()

        for key, value in eval_metrics.items():
            eval_metrics[key] = torch.cat(value, dim=0).contiguous().cpu()

        return eval_metrics

    def _audit_logger(self) -> RLAuditLogger | None:
        return _get_worker_audit_logger(self, "env")

    def _audit_record(self, event: str, **payload: Any) -> None:
        _record_worker_audit(self, "env", event, payload)

    @staticmethod
    def _build_rollout_control(
        *,
        complete: bool,
        reason: str,
        epoch: int,
        chunk_count: int,
    ) -> dict[str, Any]:
        return {
            "complete": bool(complete),
            "reason": str(reason),
            "epoch": int(epoch),
            "chunk_count": int(chunk_count),
        }

    def _send_train_env_batch(
        self,
        rollout_channel,
        env_output: EnvOutput,
        *,
        stage_id: int = 0,
        rollout_complete: bool = False,
        reason: str = "",
        epoch: int = -1,
        chunk_count: int = -1,
    ) -> None:
        env_batch = env_output.to_dict()
        payload = {
            "obs": env_batch["obs"],
            "final_obs": env_batch["final_obs"],
        }
        if rollout_complete:
            payload[ENACTIVE_ROLLOUT_CONTROL_KEY] = self._build_rollout_control(
                complete=True,
                reason=reason or "rollout_window_complete",
                epoch=epoch,
                chunk_count=chunk_count,
            )
        self._send_observation(rollout_channel, payload, stage_id=stage_id)

    async def interact(
        self,
        input_channel,
        rollout_channel,
        reward_channel,
        actor_channel=None,
    ):
        self._begin_rollout_update()
        return await super().interact(
            input_channel,
            rollout_channel,
            reward_channel,
            actor_channel,
        )

    @Worker.timer("run_interact_once")
    async def _run_interact_once(
        self,
        input_channel,
        rollout_channel,
        reward_channel,
        actor_channel=None,
        *,
        cooperative_yield: bool,
    ) -> dict[str, torch.Tensor]:
        self.trajectory_builders = [
            _ChunkedTrajectoryBuilder(
                max_episode_length=self.cfg.env.train.max_episode_steps,
            )
            for _ in range(self.stage_num)
        ]
        env_metrics = defaultdict(list)
        stop_update = False

        for epoch in range(self.rollout_epoch):
            if stop_update:
                break
            if epoch == 0 and self._prefetched_train_bootstrap is not None:
                env_outputs = self._prefetched_train_bootstrap
                self._prefetched_train_bootstrap = None
            else:
                env_outputs = self._bootstrap_and_send_train(rollout_channel)

            for chunk_step_idx in range(self.n_train_chunk_steps):
                for stage_id in range(self.stage_num):
                    if cooperative_yield:
                        await asyncio.sleep(0)

                    env_output = env_outputs[stage_id]
                    curr_obs = env_output.obs
                    if env_output.intervene_actions is not None:
                        self.trajectory_builders[stage_id].update_last_actions(
                            env_output.intervene_actions,
                            env_output.intervene_flags,
                        )

                    reward_model_output = None
                    if reward_channel is not None and chunk_step_idx != 0:
                        reward_model_output = self.get_reward_model_output(
                            env_output,
                            send_channel=reward_channel,
                            recv_channel=input_channel,
                            stage_id=stage_id,
                        )
                        if reward_model_output is not None:
                            env_metrics["reward_model_output"].append(
                                reward_model_output.detach().float().reshape(-1).cpu()
                            )

                    rollout_result = self._receive_policy_output(input_channel, stage_id=stage_id)
                    rewards = self.compute_bootstrap_rewards(
                        env_output,
                        rollout_result.bootstrap_values,
                        reward_model_output,
                    )
                    chunk_step_result = ChunkStepResult(
                        actions=rollout_result.forward_inputs.get("action", None),
                        prev_logprobs=(
                            rollout_result.prev_logprobs
                            if self.collect_prev_infos
                            else None
                        ),
                        prev_values=(
                            rollout_result.prev_values
                            if self.collect_prev_infos
                            else None
                        ),
                        forward_inputs=rollout_result.forward_inputs,
                        versions=rollout_result.versions,
                        dones=env_output.dones,
                        truncations=env_output.truncations,
                        terminations=env_output.terminations,
                        rewards=rewards,
                    )
                    self.trajectory_builders[stage_id].append_step_result(chunk_step_result)
                    if (
                        self.reward_mode == "history_buffer"
                        and self.history_reward_assign
                        and reward_model_output is not None
                    ):
                        self.assign_history_reward(stage_id, reward_model_output)
                    if rollout_result.intervene_flags is not None:
                        self.trajectory_builders[stage_id].mark_last_step_with_intervene_flags(
                            rollout_result.intervene_flags
                        )

                    env_output, env_info = self.env_interact_step(
                        rollout_result.actions,
                        stage_id,
                    )
                    rollout_complete = self._all_rollout_windows_complete()
                    self._send_train_env_batch(
                        rollout_channel,
                        env_output,
                        stage_id=stage_id, rollout_complete=rollout_complete,
                        reason="all_assignments_done",
                        epoch=epoch,
                        chunk_count=chunk_step_idx + 1,
                    )
                    if rollout_complete:
                        rollout_update_status = [
                            env.rollout_update_status()
                            for env in getattr(self, "env_list", [])
                            if hasattr(env, "rollout_update_status")
                        ]
                        self._audit_record(
                            "rollout_early_stop_sent",
                            epoch=int(epoch),
                            chunk_count=int(chunk_step_idx + 1),
                            stage_id=int(stage_id),
                            auto_reset=bool(self.cfg.env.train.auto_reset),
                            reason="all_assignments_done",
                            rollout_update_status=rollout_update_status,
                        )
                        _safe_worker_log_info(
                            self,
                            "[Enactive RL] env sent rollout early stop "
                            f"rank={int(getattr(self, '_rank', 0))} "
                            f"epoch={int(epoch)} chunk={int(chunk_step_idx + 1)} "
                            f"stage={int(stage_id)}"
                        )
                    if self.collect_transitions:
                        next_obs = (
                            env_output.final_obs
                            if env_output.dones.any()
                            and self.cfg.env.train.auto_reset
                            else env_output.obs
                        )
                        self.trajectory_builders[stage_id].append_transitions(
                            curr_obs,
                            next_obs,
                        )

                    env_outputs[stage_id] = env_output
                    should_record = (
                        _has_episode_metric_events(env_output.env_infos or {})
                        or self.cfg.env.train.auto_reset
                        or self.cfg.env.train.ignore_terminations
                        or chunk_step_idx == self.n_train_chunk_steps - 1
                        or rollout_complete
                    )
                    if should_record:
                        self.record_env_metrics(env_metrics, env_info)

                if self._all_rollout_windows_complete():
                    self._post_env_early_stop_status(epoch, chunk_step_idx + 1)
                    stop_update = True
                    break

            for stage_id in range(self.stage_num):
                env_output = env_outputs[stage_id]
                if env_output.intervene_actions is not None:
                    self.trajectory_builders[stage_id].update_last_actions(
                        env_output.intervene_actions,
                        env_output.intervene_flags,
                    )

                reward_model_output = None
                if reward_channel is not None:
                    last_run = stop_update or epoch == self.rollout_epoch - 1
                    reward_model_output = self.get_reward_model_output(
                        env_output,
                        send_channel=reward_channel,
                        recv_channel=input_channel,
                        stage_id=stage_id,
                        last_run=last_run,
                    )
                    if reward_model_output is not None:
                        env_metrics["reward_model_output"].append(
                            reward_model_output.detach().float().reshape(-1).cpu()
                        )
                rollout_result = self._receive_policy_output(input_channel, stage_id=stage_id)
                rewards = self.compute_bootstrap_rewards(
                    env_output,
                    rollout_result.bootstrap_values,
                    reward_model_output,
                )
                chunk_step_result = ChunkStepResult(
                    prev_values=(
                        rollout_result.prev_values if self.collect_prev_infos else None
                    ),
                    dones=env_output.dones,
                    truncations=env_output.truncations,
                    terminations=env_output.terminations,
                    rewards=rewards,
                )
                self.trajectory_builders[stage_id].append_step_result(chunk_step_result)
                if (
                    self.reward_mode == "history_buffer"
                    and self.history_reward_assign
                    and reward_model_output is not None
                ):
                    self.assign_history_reward(stage_id, reward_model_output)

            if self.use_training_pipeline and actor_channel is not None:
                await self.send_rollout_trajectories_pipeline(
                    self.trajectory_builders,
                    actor_channel,
                )
                self.trajectory_builders = [
                    _ChunkedTrajectoryBuilder(
                        max_episode_length=self.cfg.env.train.max_episode_steps,
                    )
                    for _ in range(self.stage_num)
                ]

            self.store_last_obs_and_intervened_info(env_outputs)
            self.finish_rollout()

        if not self.use_training_pipeline and actor_channel is not None:
            for stage_id in range(self.stage_num):
                await self.send_rollout_trajectories(
                    self.trajectory_builders[stage_id],
                    actor_channel,
                )
            self.trajectory_builders = []
            gc.collect()

        for key, value in env_metrics.items():
            env_metrics[key] = torch.cat(value, dim=0).contiguous().cpu()

        return env_metrics

    def _post_env_early_stop_status(self, epoch: int, chunk_count: int) -> None:
        for env in getattr(self, "env_list", []):
            if not hasattr(env, "post_runtime_status"):
                continue
            env.post_runtime_status(
                "rollout_window_complete",
                f"rollout window complete at epoch {int(epoch)} after {int(chunk_count)} chunks",
            )

    def _begin_rollout_update(self) -> None:
        if self.only_eval or not self.cfg.env.train.auto_reset:
            return
        for stage_id, env in enumerate(self.env_list):
            if not hasattr(env, "begin_rollout_update"):
                continue
            obs = env.begin_rollout_update()
            if obs is None:
                continue
            if stage_id < len(self.last_obs_list):
                self.last_obs_list[stage_id] = obs
                self.last_intervened_info_list[stage_id] = (None, None)
            else:
                self.last_obs_list.append(obs)
                self.last_intervened_info_list.append((None, None))

class EnactiveUEEnvWorker(EnactiveChunkedEnvWorker):
    """Instantiate UE envs behind the generic chunked RL worker."""

    env_label = "ue"

    def _env_class(self) -> Any:
        from enactive.training.rl.env_workers.ue import UEEnv

        return UEEnv


class EnactiveHabitatEnvWorker(EnactiveChunkedEnvWorker):
    """Instantiate Habitat envs behind the generic chunked RL worker."""

    env_label = "habitat"

    def _env_class(self) -> Any:
        from enactive.training.rl.env_workers.habitat import HabitatRLEnv

        return HabitatRLEnv




def _has_episode_metric_events(infos: dict[str, Any]) -> bool:
    return infos.get("_final_info") is not None and isinstance(
        (infos.get("final_info") or {}).get("episode"), dict
    )


def _env_auto_reset(env: Any) -> bool:
    current = env
    visited = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if hasattr(current, "auto_reset"):
            return bool(getattr(current, "auto_reset"))
        current = getattr(current, "env", None)
    return True


def _actions_to_chunk_payload(actions: Any) -> list[Any]:
    if isinstance(actions, torch.Tensor):
        return actions.detach().cpu().tolist()
    if isinstance(actions, np.ndarray):
        return actions.tolist()
    if hasattr(actions, "detach"):
        return actions.detach().cpu().tolist()
    if hasattr(actions, "tolist"):
        return actions.tolist()
    return list(actions)


def _post_env_debug_status(env: Any, phase: str, message: str = "") -> None:
    current = env
    visited = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if hasattr(current, "post_runtime_status"):
            current.post_runtime_status(phase, message)
            return
        current = getattr(current, "env", None)
