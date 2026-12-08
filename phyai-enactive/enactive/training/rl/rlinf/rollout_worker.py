"""Rollout worker adapter for Enactive RLinf runtime."""

from __future__ import annotations

from typing import Any

import torch
from tqdm import tqdm

from rlinf.data.schema.embodied_types import (
    PolicyOutput,
)
from rlinf.workers.rollout.hf.huggingface_worker import (
    MultiStepRolloutWorker,
)
from enactive.training.rl.common.audit import RLAuditLogger, summarize_tensor


from enactive.training.rl.rlinf.losses import (
    ENACTIVE_ROLLOUT_CONTROL_KEY,
    _get_worker_audit_logger,
    _record_worker_audit,
    _safe_worker_log_info,
)

class EnactiveRolloutWorker(MultiStepRolloutWorker):
    """Pass the rollout mode to dynamically registered Enactive policies."""

    def init_worker(self):
        from enactive.training.rl.registration import register_rlinf_components

        register_rlinf_components(force=True)
        super().init_worker()

    def _audit_logger(self) -> RLAuditLogger | None:
        return _get_worker_audit_logger(self, "rollout")

    def _audit_record(self, event: str, **payload: Any) -> None:
        _record_worker_audit(self, "rollout", event, payload)

    @torch.no_grad()
    def predict(self, env_obs: dict[str, Any], mode: str = "train"):
        actions, result = self.hf_model.predict_action_batch(
            env_obs=env_obs,
            mode=mode,
        )
        result["expert_label_flag"] = False
        if not isinstance(actions, torch.Tensor):
            actions = torch.as_tensor(actions)
        return actions, result

    def _final_rollout_versions(
        self,
        actions: torch.Tensor,
        result: dict[str, Any],
    ) -> torch.Tensor:
        version = float(getattr(self, "version", 0))
        prev_logprobs = result.get("prev_logprobs")
        if isinstance(prev_logprobs, torch.Tensor):
            return torch.full_like(prev_logprobs, version, dtype=torch.float32)
        return torch.full(
            (int(actions.shape[0]), 1),
            version,
            dtype=torch.float32,
            device=actions.device,
        )

    async def recv_env_output(self, input_channel, mode="train", stage_id=0):
        def merge(batches):
            merged = self._merge_obs_batches(batches)
            control = self._merge_enactive_rollout_controls(batches)
            if control is not None:
                merged[ENACTIVE_ROLLOUT_CONTROL_KEY] = control
            return merged
        return await self.recv_from(
            group_name=self.cfg.env.group_name, channel=input_channel,
            tag="train_rollout_results" if mode == "train" else "rollout_results",
            route_key=stage_id, async_op=True,
            batch_size=self.train_batch_size if mode == "train" else self.eval_batch_size,
            merge_fn=merge, infer_batch_size_fn=self._infer_env_batch_size,
        ).async_wait()

    def _send_policy_output(self, channel, output, *, stage_id, mode="train"):
        self.send_to(group_name=self.cfg.env.group_name, channel=channel, data=output,
                     tag=f"{mode}_rollout_results", route_key=stage_id, async_op=True,
                     batch_size=self.train_batch_size if mode == "train" else self.eval_batch_size,
                     split_fn=self._split_policy_output)

    @staticmethod
    def _merge_enactive_rollout_controls(obs_batches: list[dict[str, Any]]) -> dict[str, Any] | None:
        controls = [batch.get(ENACTIVE_ROLLOUT_CONTROL_KEY) for batch in obs_batches]
        present = [control for control in controls if control is not None]
        if not present:
            return None
        if len(present) != len(obs_batches):
            raise RuntimeError(
                "partial Enactive rollout control marker received; all env shards must agree"
            )
        complete_values = {bool(control.get("complete", False)) for control in present}
        if len(complete_values) != 1:
            raise RuntimeError(
                "conflicting Enactive rollout control complete flags across env shards"
            )
        reason_values = {str(control.get("reason", "")) for control in present}
        if len(reason_values) != 1:
            raise RuntimeError(
                "conflicting Enactive rollout control reasons across env shards"
            )
        merged = dict(present[0])
        merged["complete"] = complete_values.pop()
        merged["reason"] = reason_values.pop()
        return merged

    @staticmethod
    def _enactive_rollout_complete(env_output: dict[str, Any]) -> bool:
        control = env_output.get(ENACTIVE_ROLLOUT_CONTROL_KEY)
        return isinstance(control, dict) and bool(control.get("complete", False))

    def _log_rollout_control_received(
        self,
        *,
        control: dict[str, Any],
        mode: str,
        chunk_index: int,
        stage_id: int,
    ) -> None:
        self._audit_record(
            f"{mode}_rollout_control_received",
            chunk_index=int(chunk_index),
            stage_id=int(stage_id),
            control=dict(control),
        )
        _safe_worker_log_info(
            self,
            f"[Enactive RL] {mode} rollout control received "
            f"rank={int(getattr(self, '_rank', 0))} "
            f"chunk={int(chunk_index)} stage={int(stage_id)} "
            f"reason={control.get('reason', '')}",
        )

    async def generate_one_epoch(self, input_channel, output_channel) -> bool:
        self.update_dagger_beta()
        for chunk_step_idx in range(self.n_train_chunk_steps):
            stop_after_stage_loop = False
            for stage_id in range(self.num_pipeline_stages):
                env_output = await self.recv_env_output(input_channel, stage_id=stage_id)
                if self._enactive_rollout_complete(env_output):
                    control = dict(env_output.get(ENACTIVE_ROLLOUT_CONTROL_KEY) or {})
                    stop_after_stage_loop = True
                    self._log_rollout_control_received(
                        control=control,
                        mode="train",
                        chunk_index=chunk_step_idx,
                        stage_id=int(stage_id),
                    )
                    _actions, result = self.predict(env_output["obs"])
                    rollout_result = PolicyOutput(
                        prev_values=result["prev_values"] if self.collect_prev_infos else None,
                        bootstrap_values=self.get_bootstrap_values(
                            env_output.get("final_obs", None)
                        ),
                        versions=self._final_rollout_versions(_actions, result),
                    )
                    self._send_policy_output(output_channel, rollout_result, stage_id=stage_id)
                    self._audit_record(
                        "rollout_final_value_sent",
                        epoch_chunk_index=int(chunk_step_idx),
                        stage_id=int(stage_id),
                        prev_values=summarize_tensor(rollout_result.prev_values),
                        bootstrap_values=summarize_tensor(rollout_result.bootstrap_values),
                        versions=summarize_tensor(rollout_result.versions),
                    )
                    continue
                if stop_after_stage_loop:
                    raise RuntimeError(
                        "Enactive rollout control marker must be sent by every pipeline stage "
                        "once an early stop begins"
                    )

                actions, result = self.predict(env_output["obs"])
                intervene_flags = None
                if result.get("expert_label_flag", False):
                    intervene_flags = torch.full(
                        (actions.shape[0], self.cfg.actor.model.num_action_chunks),
                        True,
                        dtype=torch.bool,
                        device=actions.device,
                    )
                rollout_result = PolicyOutput(
                    actions=actions,
                    prev_logprobs=result["prev_logprobs"]
                    if self.collect_prev_infos
                    else None,
                    prev_values=result["prev_values"]
                    if self.collect_prev_infos
                    else None,
                    bootstrap_values=self.get_bootstrap_values(
                        env_output.get("final_obs", None)
                    ),
                    intervene_flags=intervene_flags,
                    forward_inputs=result["forward_inputs"],
                    versions=torch.full_like(
                        result["prev_logprobs"],
                        float(self.version),
                        dtype=torch.float32,
                    ),
                )
                self._send_policy_output(output_channel, rollout_result, stage_id=stage_id)
            if stop_after_stage_loop:
                return True

        stopped_at_boundary = False
        for stage_id in range(self.num_pipeline_stages):
            env_output = await self.recv_env_output(input_channel, stage_id=stage_id)
            if self._enactive_rollout_complete(env_output):
                stopped_at_boundary = True
                self._log_rollout_control_received(
                    control=dict(env_output[ENACTIVE_ROLLOUT_CONTROL_KEY]),
                    mode="train",
                    chunk_index=self.n_train_chunk_steps,
                    stage_id=stage_id,
                )
            _actions, result = self.predict(env_output["obs"])
            rollout_result = PolicyOutput(
                prev_values=result["prev_values"] if self.collect_prev_infos else None,
                bootstrap_values=self.get_bootstrap_values(
                    env_output.get("final_obs", None)
                ),
                versions=self._final_rollout_versions(_actions, result),
            )
            self._send_policy_output(output_channel, rollout_result, stage_id=stage_id)
        return stopped_at_boundary

    async def generate(self, input_channel, output_channel):
        if self.enable_offload:
            self.reload_model()

        stopped_early = False
        for epoch in tqdm(
            range(self.rollout_epoch),
            desc="Generating Rollout Epochs",
            disable=(self._rank != 0),
        ):
            stopped_early = await self.generate_one_epoch(input_channel, output_channel)
            if stopped_early:
                self._audit_record(
                    "rollout_generate_end",
                    stopped_early=True,
                    epoch=int(epoch),
                )
                break
        if not stopped_early:
            self._audit_record(
                "rollout_generate_end",
                stopped_early=False,
                epoch=int(self.rollout_epoch) - 1,
            )

        if self.enable_offload:
            self.offload_model()

    async def evaluate(self, input_channel, output_channel):
        if self.enable_offload:
            self.reload_model()
        stopped_early = False
        for _epoch in tqdm(
            range(self.cfg.algorithm.eval_rollout_epoch),
            desc="Evaluating Rollout Epochs",
            disable=(self._rank != 0),
        ):
            if stopped_early:
                break
            for eval_step_idx in range(self.n_eval_chunk_steps):
                stop_after_stage_loop = False
                for stage_id in range(self.num_pipeline_stages):
                    env_output = await self.recv_env_output(input_channel, mode="eval", stage_id=stage_id)
                    if self._enactive_rollout_complete(env_output):
                        control = dict(env_output.get(ENACTIVE_ROLLOUT_CONTROL_KEY) or {})
                        stop_after_stage_loop = True
                        stopped_early = True
                        self._log_rollout_control_received(
                            control=control,
                            mode="eval",
                            chunk_index=eval_step_idx,
                            stage_id=stage_id,
                        )
                        continue
                    if stop_after_stage_loop:
                        raise RuntimeError(
                            "Enactive eval rollout control marker must be sent by every "
                            "pipeline stage once early stop begins"
                        )
                    actions, _ = self.predict(env_output["obs"], mode="eval")
                    self._send_policy_output(output_channel, PolicyOutput(actions=actions), stage_id=stage_id, mode="eval")
                if stop_after_stage_loop:
                    break

        if self.enable_offload:
            self.offload_model()


