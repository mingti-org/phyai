"""On-policy FSDP actor adapter for Enactive RLinf runtime."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.distributed import checkpoint as dcp

from rlinf.algorithms.registry import calculate_adv_and_returns, get_adv_and_returns
from rlinf.algorithms.utils import (
    kl_penalty,
    postprocess_embodied_advantages_outputs,
    preprocess_embodied_advantages_inputs,
)
from rlinf.data.schema.embodied_types import (
    Trajectory,
    convert_trajectories_to_batch,
)
from rlinf.scheduler import Worker
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.nested_dict_process import process_nested_dict_for_train, put_tensor_device, split_dict_to_chunk
from rlinf.utils.metric_utils import append_to_dict, compute_rollout_metrics, compute_split_num
from rlinf.utils.utils import (
    clear_memory,
    cpu_weight_swap,
    masked_mean,
    reshape_entropy,
    retrieve_model_state_dict_in_cpu,
)
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
from enactive.training.rl.common.audit import RLAuditLogger, summarize_tensor
from enactive.training.rl.common.status import post_json_status
from enactive.training.rl.rlinf.losses import (
    _cfg_value,
    _clip_advantages_for_loss,
    _episode_metadata,
    _expand_loss_mask_for_tensor,
    _get_worker_audit_logger,
    _masked_grpo_embodied_advantages,
    _mean_metric_values,
    _policy_loss,
    _record_worker_audit,
    _safe_masked_normalize,
    _summarize_episode_value,
    filter_policy_advantages_for_loss,
)


ENACTIVE_ROLLOUT_CONTROL_KEY = "__enactive_rollout_control__"
_CRITIC_WARMUP_PROGRESS = "_enactive_critic_warmup_progress"
_CRITIC_WARMUP_DCP_KEY = f"fsdp_checkpoint.lr_schedulers.0.{_CRITIC_WARMUP_PROGRESS}"
_CRITIC_WARMUP_PROGRESS_VERSION = 1
_CriticWarmupProgress = tuple[int, int, dict[str, Any]]


class EnactiveOnPolicyActor(EmbodiedFSDPActor):
    """Apply Enactive action masks while preserving environment rewards."""

    _NON_TRAIN_ROLLOUT_KEYS = (
        "final_info",
        "_final_info",
        "final_observation",
        "_final_observation",
    )
    _TIME_ALIGNED_ROLLOUT_KEYS = {
        "actions",
        "intervene_flags",
        "rewards",
        "terminations",
        "truncations",
        "dones",
        "prev_logprobs",
        "prev_values",
        "versions",
        "forward_inputs",
        "curr_obs",
        "next_obs",
    }
    _TRAJECTORY_TIME_FIELDS = (
        "actions",
        "intervene_flags",
        "rewards",
        "terminations",
        "truncations",
        "dones",
        "prev_logprobs",
        "prev_values",
        "versions",
        "forward_inputs",
        "curr_obs",
        "next_obs",
    )
    _BOOTSTRAP_TIME_FIELDS = {
        "terminations",
        "truncations",
        "dones",
        "prev_values",
    }

    def init_worker(self):
        from enactive.training.rl.registration import register_rlinf_components

        register_rlinf_components(force=True)
        super().init_worker()
        # Must run after RLinf builds/wraps the actor model. Enactive LoRA is applied
        # during model construction, so the reference snapshot includes the final
        # initial trainable modules rather than the pre-LoRA backbone.
        self._ensure_reference_policy_snapshot()

    def _configured_critic_warmup_steps(self) -> int:
        if not self._cfg.model.get("add_value_head", False):
            return 0
        return int(self._cfg.optim.get("critic_warmup_steps") or 0)

    def model_provider_func(self):
        model = super().model_provider_func()
        if self._rank == 0:
            from enactive.training.rl.checkpoint import capture_policy_inputs

            self._policy_export_inputs = capture_policy_inputs(self.cfg.actor.model, model)
        return model

    @staticmethod
    def _check_checkpoint_ranks(local_state: tuple, operation: str) -> None:
        world_size = torch.distributed.get_world_size()
        if world_size > 1:
            states = [None] * world_size
            torch.distributed.all_gather_object(states, local_state)
            if any(state != local_state for state in states):
                raise ValueError(f"Actor ranks disagree on critic warmup checkpoint state during {operation}")

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        """Publish warmup progress with the scheduler in the native DCP save."""
        configured_warmup_steps = self._configured_critic_warmup_steps()
        progress = None
        if configured_warmup_steps > 0:
            progress = (
                _CRITIC_WARMUP_PROGRESS_VERSION,
                self.optimizer_steps,
                self.critic_warmup_steps,
                self.grad_scaler.state_dict(),
            )
        self._check_checkpoint_ranks(
            (str(save_path), configured_warmup_steps, len(self.optimizer.param_groups), progress), "save"
        )
        if getattr(self, "_policy_export_inputs", None) is not None:
            from enactive.training.rl.checkpoint import save_actor_policy_inputs

            save_actor_policy_inputs(Path(save_path), self._policy_export_inputs)
        if progress is None:
            return super().save_checkpoint(save_path, step)

        scheduler = self.lr_scheduler
        setattr(scheduler, _CRITIC_WARMUP_PROGRESS, progress)
        try:
            super().save_checkpoint(save_path, step)
        finally:
            delattr(scheduler, _CRITIC_WARMUP_PROGRESS)

    def _validate_critic_warmup_progress(self, record: Any, saved_group_count: int) -> _CriticWarmupProgress:
        if not isinstance(record, tuple) or len(record) != 4:
            raise ValueError("Invalid critic warmup checkpoint progress")
        version, optimizer_steps, warmup_steps, scaler_state = record
        if type(version) is not int or version != _CRITIC_WARMUP_PROGRESS_VERSION:
            raise ValueError(f"Unsupported critic warmup checkpoint progress version {version!r}")
        if type(optimizer_steps) is not int or optimizer_steps < 0 or type(warmup_steps) is not int or warmup_steps < 0:
            raise ValueError("Invalid optimizer step attempts or critic warmup threshold in checkpoint")
        if warmup_steps > 0 and saved_group_count != 1:
            raise ValueError("Saved critic warmup phase disagrees with the DCP optimizer groups")
        if warmup_steps > 0:
            if warmup_steps != self._configured_critic_warmup_steps():
                raise ValueError("Saved critic warmup threshold differs from the configured threshold")
            if warmup_steps != self.critic_warmup_steps:
                raise ValueError("Restoring active critic warmup requires a fresh warmup optimizer")
            if optimizer_steps >= warmup_steps:
                raise ValueError("Saved optimizer step attempts exceed the active critic warmup range")
        if (
            not isinstance(scaler_state, dict)
            or scaler_state.keys() != self.grad_scaler.state_dict().keys()
            or any(type(value) not in (int, float) for value in scaler_state.values())
        ):
            raise ValueError("Saved GradScaler state is incompatible with the configured GradScaler")
        return optimizer_steps, warmup_steps, scaler_state

    def _read_critic_warmup_checkpoint(self, load_path: str) -> tuple[int, _CriticWarmupProgress | None]:
        """Require every actor rank to see the same layout and progress before native load."""
        error = None
        try:
            actor_path = Path(load_path)
            dcp_path = actor_path / "dcp_checkpoint"
            if not dcp_path.is_dir():
                dcp_path = actor_path
            reader = dcp.FileSystemReader(dcp_path)
            metadata = reader.read_metadata()
            visible_shards = tuple(sorted(shard.name for shard in dcp_path.glob("*.distcp")))
            if not visible_shards:
                raise FileNotFoundError(f"No DCP shards found at {dcp_path}")
            optimizer_groups = ("fsdp_checkpoint", "optimizers", "param_groups")
            group_params_keys = [
                key
                for key, path in (metadata.planner_data or {}).items()
                if path[:3] == optimizer_groups and path[4:] == ("params",)
            ]
            saved_group_count = len(group_params_keys)
            if saved_group_count == 0:
                raise ValueError(f"Missing optimizer parameter groups in DCP metadata at {dcp_path}")
            configured_warmup_steps = self._configured_critic_warmup_steps()
            progress = None
            if _CRITIC_WARMUP_DCP_KEY in metadata.state_dict_metadata:
                saved = {_CRITIC_WARMUP_DCP_KEY: None}
                dcp.load(saved, storage_reader=reader, no_dist=True)
                progress = self._validate_critic_warmup_progress(saved[_CRITIC_WARMUP_DCP_KEY], saved_group_count)
            else:
                if saved_group_count == 1:
                    group_params = dict.fromkeys(group_params_keys)
                    dcp.load(group_params, storage_reader=reader, no_dist=True)
                    if all("value_head" in name for name in group_params[group_params_keys[0]]):
                        raise ValueError(
                            f"Cannot resume critic warmup from {load_path}: the checkpoint does not save "
                            "optimizer step attempts. Use a checkpoint saved at or after the warmup transition."
                        )
                if configured_warmup_steps > 0 and self.grad_scaler.is_enabled():
                    raise ValueError(f"Cannot exactly resume {load_path}: the checkpoint does not save GradScaler state")
            local_state = (
                str(dcp_path),
                metadata.storage_meta.save_id if metadata.storage_meta else None,
                visible_shards,
                saved_group_count,
                progress,
                configured_warmup_steps,
                self.critic_warmup_steps,
                len(self.optimizer.param_groups),
                self.grad_scaler.is_enabled(),
            )
        except (Exception, dcp.CheckpointException) as exc:
            error = exc
            local_state = (type(exc).__name__, str(exc))
        self._check_checkpoint_ranks(local_state, "load")
        if error is not None:
            raise error
        return saved_group_count, progress

    def load_checkpoint(self, load_path: str) -> None:
        """Restore the saved optimizer layout and the exact warmup attempt count."""
        saved_group_count, progress = self._read_critic_warmup_checkpoint(load_path)
        saved_warmup_steps = 0 if progress is None else progress[1]
        if saved_warmup_steps == 0 and self.critic_warmup_steps > 0:
            if self.is_weight_offloaded:
                self.load_param_and_grad(self.device)
            self.optimizer = self.build_optimizer(model=self.model)
            self.lr_scheduler = self.build_lr_scheduler(optimizer=self.optimizer, optim_config=self._cfg.optim)
            self.is_optimizer_offloaded = False
            self.critic_warmup_steps = 0

        if len(self.optimizer.param_groups) != saved_group_count:
            raise ValueError(
                f"DCP checkpoint at {load_path} has {saved_group_count} optimizer groups, "
                f"but the actor has {len(self.optimizer.param_groups)}"
            )
        super().load_checkpoint(load_path)
        if progress is not None:
            optimizer_steps, warmup_steps, scaler_state = progress
            self.grad_scaler.load_state_dict(scaler_state)
            self.optimizer_steps = optimizer_steps
            self.critic_warmup_steps = warmup_steps
        elif self._configured_critic_warmup_steps() > 0:
            self.optimizer_steps = 0

    @Worker.timer("actor/recv_traj")
    async def recv_rollout_trajectories(self, input_channel) -> None:
        clear_memory(sync=False)

        send_num = self._component_placement.get_world_size("env") * self.stage_num
        recv_num = self._component_placement.get_world_size("actor")
        split_num = compute_split_num(send_num, recv_num)

        trajectories = []
        for _ in range(split_num):
            trajectory: Trajectory = await input_channel.get(async_op=True).async_wait()
            trajectories.append(trajectory)

        trajectories, padding_info = self._pad_trajectories_for_batching(trajectories)
        self.rollout_batch = convert_trajectories_to_batch(trajectories)
        if padding_info.get("pad_chunks", 0) > 0:
            self._audit_record("rollout_trajectories_padded", **padding_info)
        self.rollout_batch = self._process_received_rollout_batch(self.rollout_batch)

    def _pad_trajectories_for_batching(
        self,
        trajectories: list[Trajectory],
    ) -> tuple[list[Trajectory], dict[str, Any]]:
        actual_steps = [self._trajectory_time_steps(traj) for traj in trajectories]
        target_steps = max(actual_steps, default=0)
        if target_steps <= 0:
            return trajectories, {
                "actual_steps": actual_steps,
                "padded_steps": 0,
                "pad_chunks": 0,
                "trajectory_count": len(trajectories),
            }
        epoch_lengths = [None] * len(trajectories)
        rollout_epochs = self.cfg.env.train.rollout_epoch
        if self.cfg.algorithm.get("adv_type") == "gae" and rollout_epochs > 1:
            chunks_per_epoch = (
                self.cfg.env.train.max_steps_per_rollout_epoch // self.cfg.actor.model.num_action_chunks
            )
            if not 0 < target_steps <= chunks_per_epoch * rollout_epochs:
                raise ValueError("Enactive PPO trajectory exceeds the configured rollout chunk budget")
            epoch_lengths = [
                tuple(min(chunks_per_epoch, steps - start) for start in range(0, steps, chunks_per_epoch))
                for steps in actual_steps
            ]
            target_steps = min(target_steps, chunks_per_epoch) * rollout_epochs
        padded = [
            self._pad_trajectory_time_dim(
                traj,
                target_steps=target_steps,
                epoch_lengths=lengths,
            )
            for traj, lengths in zip(trajectories, epoch_lengths, strict=True)
        ]
        shape_padding = self._pad_trajectory_cat_shapes(padded)
        return padded, {
            "actual_steps": actual_steps,
            "padded_steps": target_steps,
            "pad_chunks": sum(max(0, target_steps - steps) for steps in actual_steps),
            "trajectory_count": len(trajectories),
            **shape_padding,
        }

    @staticmethod
    def _trajectory_time_steps(trajectory: Trajectory) -> int:
        for field_name in ("prev_logprobs", "actions", "versions", "rewards"):
            value = getattr(trajectory, field_name, None)
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                return int(value.shape[0])
        for field_name in ("forward_inputs", "curr_obs", "next_obs"):
            steps = EnactiveOnPolicyActor._dict_time_steps(getattr(trajectory, field_name, None))
            if steps > 0:
                return steps
        return 0

    @staticmethod
    def _dict_time_steps(value: Any) -> int:
        if not isinstance(value, dict):
            return 0
        for child in value.values():
            if isinstance(child, torch.Tensor) and child.ndim > 0:
                return int(child.shape[0])
            nested_steps = EnactiveOnPolicyActor._dict_time_steps(child)
            if nested_steps > 0:
                return nested_steps
        return 0

    def _pad_trajectory_time_dim(
        self,
        trajectory: Trajectory,
        *,
        target_steps: int,
        epoch_lengths: tuple[int, ...] | None = None,
    ) -> Trajectory:
        current_steps = self._trajectory_time_steps(trajectory)
        if current_steps <= 0:
            return trajectory
        padded = Trajectory(
            max_episode_length=trajectory.max_episode_length,
            model_weights_id=trajectory.model_weights_id,
        )
        for field_name in trajectory.__dataclass_fields__:
            value = getattr(trajectory, field_name)
            if field_name not in self._TRAJECTORY_TIME_FIELDS:
                setattr(padded, field_name, value)
                continue
            setattr(
                padded,
                field_name,
                self._pad_trajectory_value(
                    value,
                    current_steps=current_steps,
                    target_steps=target_steps,
                    key_path=field_name,
                    epoch_lengths=epoch_lengths,
                ),
            )
        return padded

    def _pad_trajectory_value(
        self,
        value: Any,
        *,
        current_steps: int,
        target_steps: int,
        key_path: str,
        epoch_lengths: tuple[int, ...] | None = None,
    ) -> Any:
        if isinstance(value, torch.Tensor):
            if value.ndim == 0:
                return value
            if epoch_lengths is not None:
                return self._pad_trajectory_epochs(value, epoch_lengths, target_steps, key_path)
            if int(value.shape[0]) == current_steps:
                return self._fit_tensor_time_dim(
                    value,
                    target_steps=target_steps,
                    key_path=key_path,
                )
            if self._is_bootstrap_time_key(key_path) and int(value.shape[0]) > current_steps:
                return self._fit_tensor_time_dim(
                    value,
                    target_steps=target_steps + 1,
                    key_path=key_path,
                )
            return value
        if isinstance(value, dict):
            return {
                key: self._pad_trajectory_value(
                    child,
                    current_steps=current_steps,
                    target_steps=target_steps,
                    key_path=f"{key_path}.{key}",
                    epoch_lengths=epoch_lengths,
                )
                for key, child in value.items()
            }
        return value

    def _pad_trajectory_epochs(
        self, value: torch.Tensor, epoch_lengths: tuple[int, ...], target_steps: int, key_path: str,
    ) -> torch.Tensor:
        """Keep the native bootstrap row inside its epoch before batch reshape."""
        rollout_epochs = self.cfg.env.train.rollout_epoch
        extra = int(self._is_bootstrap_time_key(key_path))
        lengths = [steps + extra for steps in epoch_lengths]
        if sum(lengths) != value.shape[0]:
            raise ValueError(f"Enactive PPO trajectory field {key_path!r} does not match its rollout epochs")
        target_epoch_steps = target_steps // rollout_epochs + extra
        if len(lengths) == rollout_epochs and all(length == target_epoch_steps for length in lengths):
            return value
        chunks = [
            self._fit_tensor_time_dim(epoch, target_steps=target_epoch_steps, key_path=key_path)
            for epoch in value.split(lengths)
        ]
        return self._fit_tensor_time_dim(
            torch.cat(chunks, dim=0), target_steps=target_epoch_steps * rollout_epochs, key_path=key_path,
        )

    def _pad_trajectory_cat_shapes(self, trajectories: list[Trajectory]) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        for field_name in ("forward_inputs", "curr_obs", "next_obs"):
            self._pad_dict_cat_shapes(
                [getattr(traj, field_name, None) for traj in trajectories],
                key_path=field_name,
                records=records,
            )
        for field_name in trajectories[0].__dataclass_fields__ if trajectories else ():
            values = [getattr(traj, field_name, None) for traj in trajectories]
            if any(isinstance(value, torch.Tensor) for value in values):
                self._pad_tensor_list_cat_shapes(
                    values,
                    key_path=field_name,
                    records=records,
                    setter=lambda index, value, name=field_name: setattr(
                        trajectories[index], name, value
                    ),
                )
        return {
            "shape_pad_tensors": len(records),
            "shape_pad_records": records[:32],
            "shape_pad_records_truncated": max(0, len(records) - 32),
        }

    def _pad_dict_cat_shapes(
        self,
        dicts: list[Any],
        *,
        key_path: str,
        records: list[dict[str, Any]],
    ) -> None:
        keys: set[str] = set()
        for value in dicts:
            if isinstance(value, dict):
                keys.update(value.keys())
        for key in sorted(keys):
            child_values = [
                value.get(key) if isinstance(value, dict) else None for value in dicts
            ]
            child_path = f"{key_path}.{key}"
            if any(isinstance(child, dict) for child in child_values):
                self._pad_dict_cat_shapes(
                    child_values,
                    key_path=child_path,
                    records=records,
                )
                continue
            if any(isinstance(child, torch.Tensor) for child in child_values):
                self._pad_tensor_list_cat_shapes(
                    child_values,
                    key_path=child_path,
                    records=records,
                    setter=lambda index, padded, child_key=key: (
                        dicts[index].__setitem__(child_key, padded)
                        if isinstance(dicts[index], dict)
                        else None
                    ),
                )

    def _pad_tensor_list_cat_shapes(
        self,
        values: list[Any],
        *,
        key_path: str,
        records: list[dict[str, Any]],
        setter: Any,
    ) -> None:
        tensors = [value for value in values if isinstance(value, torch.Tensor)]
        if not tensors:
            return
        rank = tensors[0].ndim
        if rank <= 1 or any(tensor.ndim != rank for tensor in tensors):
            return
        target_shape = list(tensors[0].shape)
        for tensor in tensors[1:]:
            for dim, size in enumerate(tensor.shape):
                if dim == 1:
                    continue
                target_shape[dim] = max(target_shape[dim], int(size))
        for index, value in enumerate(values):
            if not isinstance(value, torch.Tensor):
                continue
            if all(dim == 1 or int(value.shape[dim]) == target_shape[dim] for dim in range(rank)):
                continue
            padded = self._pad_tensor_cat_dims(
                value,
                target_shape=target_shape,
                key_path=key_path,
            )
            setter(index, padded)
            records.append(
                {
                    "key": key_path,
                    "original_shape": list(value.shape),
                    "target_shape": target_shape,
                }
            )

    @staticmethod
    def _pad_tensor_cat_dims(
        value: torch.Tensor,
        *,
        target_shape: list[int],
        key_path: str,
    ) -> torch.Tensor:
        pad_spec: list[int] = []
        for dim in reversed(range(value.ndim)):
            if dim == 1:
                pad_spec.extend((0, 0))
                continue
            pad_after = int(target_shape[dim]) - int(value.shape[dim])
            pad_spec.extend((0, max(0, pad_after)))
        if not any(pad_spec):
            return value
        pad_value = EnactiveOnPolicyActor._cat_shape_pad_value(value, key_path)
        return torch.nn.functional.pad(value, tuple(pad_spec), value=pad_value).contiguous()

    @staticmethod
    def _cat_shape_pad_value(value: torch.Tensor, key_path: str) -> float | int | bool:
        lowered = key_path.lower()
        if value.dtype == torch.bool:
            return False
        if lowered.endswith("attention_mask") or lowered.endswith("action_valid_mask"):
            return 0
        return 0

    @classmethod
    def _is_bootstrap_time_key(cls, key_path: str) -> bool:
        return key_path.split(".", 1)[0] in cls._BOOTSTRAP_TIME_FIELDS

    @staticmethod
    def _cfg_get(section: Any, key: str, default: Any = None) -> Any:
        if hasattr(section, "get"):
            return section.get(key, default)
        return getattr(section, key, default)

    def _post_runtime_status(self, phase: str, message: str = "") -> None:
        if int(getattr(self, "_rank", 0)) != 0:
            return
        global_step = getattr(self, "global_step", None)
        if global_step is None:
            global_step = getattr(self, "version", -1)
        payload = {
            "phase": str(phase),
            "message": str(message),
            "global_step": int(global_step),
        }
        endpoints = list(_cfg_value(self.cfg, ("env", "train", "status_endpoints"), []) or [])
        for endpoint in endpoints:
            if not hasattr(endpoint, "get"):
                continue
            url = str(endpoint.get("url", "")).strip()
            if not url:
                continue
            try:
                post_json_status(
                    url,
                    payload,
                    timeout=float(endpoint.get("timeout", 2.0)),
                )
            except Exception:
                logging.getLogger(__name__).debug(
                    "failed to post runtime status phase=%s endpoint=%s",
                    phase,
                    url,
                    exc_info=True,
                )

    def _ensure_reference_policy_snapshot(self) -> None:
        kl_beta = float(
            getattr(self, "kl_beta", self._cfg_get(self.cfg.algorithm, "kl_beta", 0.0))
        )
        reinpp_kl_beta = float(
            getattr(
                self,
                "reinpp_kl_beta",
                self._cfg_get(self.cfg.algorithm, "reinpp_kl_beta", 0.0),
            )
        )
        combine_reference_model = bool(
            getattr(
                self,
                "combine_reference_model",
                self._cfg_get(self.cfg.actor, "combine_reference_model", True),
            )
        )
        if (
            (kl_beta > 0 or reinpp_kl_beta > 0)
            and combine_reference_model
            and getattr(self, "ref_policy_state_dict", None) is None
        ):
            self.ref_policy_state_dict = retrieve_model_state_dict_in_cpu(self.model)
            self.offload_model_buffer = {}

    @staticmethod
    def _strip_non_train_rollout_fields(rollout_batch: dict[str, Any]) -> dict[str, Any]:
        for key in EnactiveOnPolicyActor._NON_TRAIN_ROLLOUT_KEYS:
            rollout_batch.pop(key, None)
        return rollout_batch

    @staticmethod
    def _compute_action_chunk_masks(
        action_mask: torch.Tensor,
        *,
        reward_type: str = "action_level",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        loss_mask = action_mask.to(dtype=torch.bool)
        loss_mask_sum = loss_mask.sum(dim=(0, 2), keepdim=True).clamp_min(1)
        loss_mask_sum = loss_mask_sum.expand_as(loss_mask)
        if str(reward_type).lower() == "chunk_level":
            loss_mask = loss_mask.any(dim=-1, keepdim=True)
            loss_mask_sum = loss_mask_sum[..., -1:]
        return loss_mask, loss_mask_sum

    @staticmethod
    def _finite_tensor_stats(tensor: torch.Tensor) -> dict[str, Any]:
        values = tensor.detach().float().reshape(-1)
        finite_mask = torch.isfinite(values)
        finite_values = values[finite_mask]
        stats: dict[str, Any] = {
            "count": int(values.numel()),
            "nan_count": int(torch.isnan(values).sum().item()),
            "inf_count": int(torch.isinf(values).sum().item()),
            "finite_count": int(finite_mask.sum().item()),
            "min": None,
            "max": None,
            "mean": None,
        }
        if finite_values.numel():
            stats.update(
                {
                    "min": float(finite_values.min().item()),
                    "max": float(finite_values.max().item()),
                    "mean": float(finite_values.mean().item()),
                }
            )
        return stats

    @staticmethod
    def _tensor_metric_to_float(value: Any) -> float | None:
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return None
            scalar = float(value.detach().float().cpu().item())
        elif isinstance(value, (int, float)):
            scalar = float(value)
        else:
            return None
        return scalar if np.isfinite(scalar) else None

    def _policy_update_skip_reason(
        self,
        metrics_data: dict[str, Any],
        *,
        advantage_filter_info: dict[str, Any] | None = None,
    ) -> dict[str, float | str] | None:
        if bool(self.cfg.algorithm.get("policy_skip_if_no_active_advantage", False)):
            filter_info = advantage_filter_info or {}
            if filter_info.get("applied"):
                active_count = int(filter_info.get("active_count", 0) or 0)
                if active_count <= 0:
                    return {
                        "reason": "policy_skip_if_no_active_advantage",
                        "metric": "actor/policy_advantage_active_count",
                        "value": float(active_count),
                        "score": float(active_count),
                        "limit": 1.0,
                    }
        checks = {
            "policy_skip_max_abs_kl": ("actor/raw_approx_kl", True),
            "policy_skip_max_clip_fraction": ("actor/clip_fraction", False),
            "policy_skip_max_ratio_abs": ("actor/raw_ratio_abs", False),
        }
        for cfg_key, (metric_key, use_abs) in checks.items():
            limit = float(self.cfg.algorithm.get(cfg_key, 0.0) or 0.0)
            if limit <= 0.0:
                continue
            value = self._tensor_metric_to_float(metrics_data.get(metric_key))
            if value is None:
                continue
            score = abs(value) if use_abs else value
            if score > limit:
                return {
                    "reason": cfg_key,
                    "metric": metric_key,
                    "value": float(value),
                    "score": float(score),
                    "limit": float(limit),
                }
        return None

    @staticmethod
    def _summarize_raw_policy_drift(
        *,
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        loss_mask: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        raw_log_ratio = logprobs.detach().float() - old_logprobs.detach().float()
        mask = _expand_loss_mask_for_tensor(loss_mask, raw_log_ratio)
        if mask is None:
            mask = torch.ones_like(raw_log_ratio, dtype=torch.bool)
        valid_count = mask.count_nonzero().clamp_min(1)
        raw_approx_kl = -torch.where(mask, raw_log_ratio, 0.0).sum() / valid_count
        raw_ratio_abs = masked_mean(
            torch.expm1(raw_log_ratio).abs(),
            mask,
        )
        return {
            "actor/raw_approx_kl": raw_approx_kl.detach(),
            "actor/raw_ratio_abs": raw_ratio_abs.detach(),
        }

    @staticmethod
    def _summarize_ppo_clip_fraction(
        *,
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        loss_mask: torch.Tensor | None,
        clip_ratio_low: float,
        clip_ratio_high: float,
    ) -> dict[str, torch.Tensor]:
        log_ratio = logprobs.detach().float() - old_logprobs.detach().float()
        mask = _expand_loss_mask_for_tensor(loss_mask, log_ratio)
        if mask is None:
            mask = torch.ones_like(log_ratio, dtype=torch.bool)
        ratio = torch.exp(log_ratio)
        clipped = (ratio < (1.0 - clip_ratio_low)) | (ratio > (1.0 + clip_ratio_high))
        valid_count = mask.count_nonzero().clamp_min(1)
        clip_fraction = torch.where(mask, clipped, False).sum().float() / valid_count
        return {
            "actor/enactive_clip_fraction": clip_fraction.detach(),
            "actor/clip_fraction": clip_fraction.detach(),
        }

    @staticmethod
    def _summarize_ppo_value_microbatch(
        *,
        returns: torch.Tensor,
        values: torch.Tensor,
        loss_mask: torch.Tensor | None,
        metrics_data: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if loss_mask is None:
            mask = torch.ones_like(returns, dtype=torch.bool)
            mask_shape_matches_returns = True
        else:
            mask = loss_mask.to(device=returns.device, dtype=torch.bool)
            mask_shape_matches_returns = tuple(mask.shape) == tuple(returns.shape)
        summary: dict[str, Any] = {
            "returns_shape": list(returns.shape),
            "values_shape": list(values.shape),
            "loss_mask_shape": list(mask.shape),
            "mask_shape_matches_returns": bool(mask_shape_matches_returns),
            "loss_mask_valid_count": int(mask.sum().item()),
            "returns_nan_count": int(torch.isnan(returns.detach().float()).sum().item()),
            "returns_inf_count": int(torch.isinf(returns.detach().float()).sum().item()),
            "values_nan_count": int(torch.isnan(values.detach().float()).sum().item()),
            "values_inf_count": int(torch.isinf(values.detach().float()).sum().item()),
            "critic_explained_variance": None,
            "critic_value_loss": None,
        }
        metrics_data = metrics_data or {}
        summary["critic_explained_variance"] = EnactiveOnPolicyActor._tensor_metric_to_float(
            metrics_data.get("critic/explained_variance")
        )
        summary["critic_value_loss"] = EnactiveOnPolicyActor._tensor_metric_to_float(
            metrics_data.get("critic/value_loss")
        )
        if not mask_shape_matches_returns or tuple(values.shape) != tuple(returns.shape):
            summary.update(
                {
                    "masked_return_count": 0,
                    "returns_variance_defined": False,
                    "masked_returns_var_biased": None,
                    "masked_returns_var_unbiased": None,
                    "masked_value_residual_var_biased": None,
                    "masked_returns": None,
                    "masked_values": None,
                }
            )
            return summary

        masked_returns = returns[mask].detach().float()
        masked_values = values[mask].detach().float()
        count = int(masked_returns.numel())
        summary["masked_return_count"] = count
        summary["returns_variance_defined"] = bool(count > 1)
        summary["masked_returns"] = EnactiveOnPolicyActor._finite_tensor_stats(masked_returns)
        summary["masked_values"] = EnactiveOnPolicyActor._finite_tensor_stats(masked_values)
        if count > 0:
            summary["masked_returns_var_biased"] = float(
                torch.var(masked_returns, unbiased=False).item()
            )
            residuals = masked_returns - masked_values
            summary["masked_value_residual_var_biased"] = float(
                torch.var(residuals, unbiased=False).item()
            )
        else:
            summary["masked_returns_var_biased"] = None
            summary["masked_value_residual_var_biased"] = None
        if count > 1:
            summary["masked_returns_var_unbiased"] = float(
                torch.var(masked_returns, unbiased=True).item()
            )
        else:
            summary["masked_returns_var_unbiased"] = None
        return summary

    def _train_batch_size_per_rank(self) -> int:
        world_size = int(getattr(self, "_world_size", 1))
        global_batch_size = int(getattr(self.cfg.actor, "global_batch_size"))
        return max(1, global_batch_size // max(1, world_size))

    def _rollout_epoch(self) -> int:
        algorithm = self._cfg_get(getattr(self, "cfg", None), "algorithm", None)
        return max(1, int(self._cfg_get(algorithm, "rollout_epoch", 1)))

    def _padding_target_steps(
        self,
        batch: dict[str, Any],
        *,
        require_rollout_epoch_multiple: bool,
    ) -> tuple[int, int, int] | None:
        reference = batch.get("prev_logprobs")
        if not isinstance(reference, torch.Tensor):
            reference = batch.get("rewards")
        if not isinstance(reference, torch.Tensor) or reference.ndim < 2:
            return None
        current_steps = int(reference.shape[0])
        batch_dim = int(reference.shape[1])
        if current_steps <= 0 or batch_dim <= 0:
            return None
        per_rank_batch = self._train_batch_size_per_rank()
        rollout_epoch = self._rollout_epoch() if require_rollout_epoch_multiple else 1
        target_steps = current_steps
        while (
            target_steps % rollout_epoch
            or (target_steps * batch_dim) % per_rank_batch
        ):
            target_steps += 1
        return current_steps, target_steps, batch_dim

    def _pad_rollout_batch_for_actor_training(
        self,
        batch: dict[str, Any],
        *,
        require_rollout_epoch_multiple: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        target = self._padding_target_steps(
            batch,
            require_rollout_epoch_multiple=require_rollout_epoch_multiple,
        )
        if target is None:
            return batch, {
                "actual_steps": 0,
                "padded_steps": 0,
                "pad_chunks": 0,
                "batch_dim": 0,
            }
        current_steps, target_steps, batch_dim = target
        rollout_epoch = self._rollout_epoch() if require_rollout_epoch_multiple else 1
        bootstrap_target_steps = target_steps + 1
        while bootstrap_target_steps % rollout_epoch:
            bootstrap_target_steps += 1
        if target_steps == current_steps and bootstrap_target_steps == current_steps + 1:
            return batch, {
                "actual_steps": current_steps,
                "padded_steps": target_steps,
                "bootstrap_padded_steps": bootstrap_target_steps,
                "pad_chunks": 0,
                "bootstrap_pad_chunks": 0,
                "batch_dim": batch_dim,
            }
        padded = dict(batch)
        for key, value in list(padded.items()):
            if key not in self._TIME_ALIGNED_ROLLOUT_KEYS:
                continue
            padded[key] = self._pad_time_aligned_value(
                value,
                current_steps=current_steps,
                target_steps=target_steps,
                bootstrap_target_steps=bootstrap_target_steps,
                key_path=key,
            )
        return padded, {
            "actual_steps": current_steps,
            "padded_steps": target_steps,
            "bootstrap_padded_steps": bootstrap_target_steps,
            "pad_chunks": target_steps - current_steps,
            "bootstrap_pad_chunks": bootstrap_target_steps - (current_steps + 1),
            "batch_dim": batch_dim,
        }

    def _pad_time_aligned_value(
        self,
        value: Any,
        *,
        current_steps: int,
        target_steps: int,
        bootstrap_target_steps: int,
        key_path: str,
    ) -> Any:
        if isinstance(value, torch.Tensor):
            if value.ndim == 0:
                return value
            if int(value.shape[0]) == current_steps:
                return self._fit_tensor_time_dim(
                    value,
                    target_steps=target_steps,
                    key_path=key_path,
                )
            if int(value.shape[0]) == current_steps + 1:
                return self._fit_tensor_time_dim(
                    value,
                    target_steps=bootstrap_target_steps,
                    key_path=key_path,
                )
            if self._is_bootstrap_time_key(key_path) and int(value.shape[0]) > current_steps:
                return self._fit_tensor_time_dim(
                    value,
                    target_steps=bootstrap_target_steps,
                    key_path=key_path,
                )
            return value
        if isinstance(value, dict):
            return {
                key: self._pad_time_aligned_value(
                    child,
                    current_steps=current_steps,
                    target_steps=target_steps,
                    bootstrap_target_steps=bootstrap_target_steps,
                    key_path=f"{key_path}.{key}",
                )
                for key, child in value.items()
            }
        return value

    @staticmethod
    def _fit_tensor_time_dim(
        value: torch.Tensor,
        *,
        target_steps: int,
        key_path: str,
    ) -> torch.Tensor:
        current_steps = int(value.shape[0])
        if current_steps == int(target_steps):
            return value
        if current_steps > int(target_steps):
            return value[: int(target_steps)].contiguous()
        pad_steps = int(target_steps) - current_steps
        pad_shape = (pad_steps, *value.shape[1:])
        pad = torch.zeros(
            pad_shape,
            dtype=value.dtype,
            device=value.device,
        )
        if key_path.endswith("action_valid_mask"):
            pad = pad.to(dtype=torch.bool)
        return torch.cat([value, pad], dim=0).contiguous()

    def _align_bootstrap_rollout_fields(
        self,
        batch: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        reference = batch.get("rewards")
        if not isinstance(reference, torch.Tensor):
            reference = batch.get("prev_logprobs")
        if not isinstance(reference, torch.Tensor) or reference.ndim < 2:
            return batch, {"applied": False}
        target_steps = int(reference.shape[0])
        bootstrap_steps = target_steps + 1
        aligned = dict(batch)
        records: list[dict[str, Any]] = []
        for key in sorted(self._BOOTSTRAP_TIME_FIELDS):
            value = aligned.get(key)
            if not isinstance(value, torch.Tensor) or value.ndim == 0:
                continue
            original_shape = list(value.shape)
            fitted = self._fit_tensor_time_dim(
                value,
                target_steps=bootstrap_steps,
                key_path=key,
            )
            if tuple(fitted.shape) != tuple(value.shape):
                aligned[key] = fitted
                records.append(
                    {
                        "key": key,
                        "original_shape": original_shape,
                        "target_shape": list(fitted.shape),
                    }
                )
        info = {
            "applied": bool(records),
            "target_steps": target_steps,
            "bootstrap_steps": bootstrap_steps,
            "records": records,
            "shapes": {
                key: list(value.shape)
                for key, value in aligned.items()
                if key in self._BOOTSTRAP_TIME_FIELDS | {"rewards", "prev_logprobs"}
                and isinstance(value, torch.Tensor)
            },
        }
        return aligned, info

    def _assert_rollout_batch_divisible_for_actor_training(
        self,
        batch: dict[str, Any],
    ) -> None:
        reference = batch.get("prev_logprobs")
        if not isinstance(reference, torch.Tensor) or reference.ndim < 2:
            return
        current_steps = int(reference.shape[0])
        batch_dim = int(reference.shape[1])
        batch_size_per_rank = self._train_batch_size_per_rank()
        if current_steps <= 0 or batch_dim <= 0:
            return
        rollout_items = current_steps * batch_dim
        if rollout_items % batch_size_per_rank:
            raise ValueError(
                "Enactive rollout batch is incompatible with actor.global_batch_size: "
                f"{current_steps} steps * {batch_dim} slots = {rollout_items} items "
                f"is not divisible by per-rank actor batch size {batch_size_per_rank}. "
                "Fix env rollout_epoch/worker count instead of padding actor input."
            )

    def _process_received_rollout_batch(self, rollout_batch):
        uses_gae = self.cfg.algorithm.get("adv_type") == "gae"
        pre_padding = {}
        if not uses_gae:
            rollout_batch, pre_padding = self._pad_rollout_batch_for_actor_training(
                rollout_batch,
                require_rollout_epoch_multiple=True,
            )
        batch = super()._process_received_rollout_batch(rollout_batch)
        batch, post_padding = self._pad_rollout_batch_for_actor_training(
            batch,
            require_rollout_epoch_multiple=False,
        )
        batch, bootstrap_alignment = self._align_bootstrap_rollout_fields(batch)
        self._assert_rollout_batch_divisible_for_actor_training(batch)
        if str(getattr(self.cfg.algorithm, "adv_type", "")).lower() == "grpo":
            self._assert_grpo_group_metadata_consistent(
                batch,
                group_size=int(self.cfg.algorithm.group_size),
            )
        episode_metadata = _episode_metadata(batch)
        valid_rollout_mask = self._valid_rollout_mask_from_final_info(batch)
        batch = self._strip_non_train_rollout_fields(batch)
        action_mask = batch.get("forward_inputs", {}).pop("action_valid_mask", None)
        if action_mask is None:
            raise ValueError("Enactive rollout is missing forward_inputs.action_valid_mask")
        if uses_gae:
            batch["rewards"] = batch["rewards"].masked_fill(~action_mask.bool(), 0)
        reward_type = getattr(self.cfg.algorithm, "reward_type", "action_level")
        loss_mask, loss_mask_sum = self._compute_action_chunk_masks(
            action_mask,
            reward_type=reward_type,
        )
        if valid_rollout_mask is not None:
            loss_mask = loss_mask & valid_rollout_mask.view(1, -1, 1).to(
                device=loss_mask.device,
                dtype=torch.bool,
            )
        batch["loss_mask"] = loss_mask
        batch["loss_mask_sum"] = loss_mask_sum
        if valid_rollout_mask is not None:
            batch["valid_rollout_mask"] = valid_rollout_mask
        self._audit_rollout_batch_received(
            batch,
            episode_metadata=episode_metadata,
            loss_mask=loss_mask,
            valid_rollout_mask=valid_rollout_mask,
            padding_info={
                "pre_rlinf": pre_padding,
                "post_rlinf": post_padding,
                "bootstrap_alignment": bootstrap_alignment,
            },
        )
        self._post_runtime_status(
            "rollout_batch_received",
            "actor received rollout batch",
        )
        return batch

    def _audit_logger(self) -> RLAuditLogger | None:
        return _get_worker_audit_logger(self, "actor")

    def _audit_record(self, event: str, **payload: Any) -> None:
        _record_worker_audit(self, "actor", event, payload)

    def _audit_rollout_batch_received(
        self,
        batch: dict[str, Any],
        *,
        episode_metadata: dict[str, Any],
        loss_mask: torch.Tensor,
        valid_rollout_mask: torch.Tensor | None,
        padding_info: dict[str, Any] | None = None,
    ) -> None:
        self._audit_record(
            "rollout_batch_received",
            train_batch_size_per_rank=self._train_batch_size_per_rank(),
            reward_type=str(getattr(self.cfg.algorithm, "reward_type", "")),
            adv_type=str(getattr(self.cfg.algorithm, "adv_type", "")),
            structural_padding=padding_info or {},
            prev_logprobs=summarize_tensor(batch.get("prev_logprobs")),
            rewards=summarize_tensor(batch.get("rewards")),
            dones=summarize_tensor(batch.get("dones")),
            loss_mask=summarize_tensor(loss_mask),
            loss_mask_valid_count=int(loss_mask.to(dtype=torch.bool).sum().item()),
            valid_rollout_mask=summarize_tensor(valid_rollout_mask)
            if valid_rollout_mask is not None
            else None,
            episode={
                key: _summarize_episode_value(value)
                for key, value in episode_metadata.items()
            },
        )

    @staticmethod
    def _valid_rollout_mask_from_final_info(batch: dict[str, Any]) -> torch.Tensor | None:
        final_info = batch.get("final_info") or batch.get("_final_info")
        if not isinstance(final_info, dict):
            return None
        episode = final_info.get("episode")
        if not isinstance(episode, dict) or "invalid_rollout" not in episode:
            return None
        invalid = episode["invalid_rollout"].to(dtype=torch.bool)
        if invalid.ndim == 1:
            return ~invalid
        batch_dim = 1 if invalid.ndim >= 2 else 0
        reduce_dims = tuple(dim for dim in range(invalid.ndim) if dim != batch_dim)
        return ~invalid.any(dim=reduce_dims)

    @staticmethod
    def _assert_grpo_group_metadata_consistent(
        batch: dict[str, Any],
        *,
        group_size: int,
    ) -> None:
        if group_size <= 1:
            return
        episode = _episode_metadata(batch)
        if not episode:
            return
        for key in ("group_id", "reset_state_id"):
            values = episode.get(key)
            if not isinstance(values, torch.Tensor):
                continue
            flat = values.detach().reshape(-1).to(dtype=torch.long)
            if flat.numel() == 0:
                continue
            if flat.numel() % group_size:
                raise ValueError(
                    "GRPO group metadata is incomplete: "
                    f"{key} has {flat.numel()} values, not divisible by group_size={group_size}"
                )
            grouped = flat.reshape(-1, group_size)
            first = grouped[:, :1]
            mismatched = grouped != first
            if bool(mismatched.any().item()):
                bad_group = int(mismatched.any(dim=1).nonzero()[0].item())
                raise ValueError(
                    f"GRPO group metadata mismatch for {key} in group offset {bad_group}: "
                    f"{grouped[bad_group].tolist()}"
                )

    @staticmethod
    def _aggregate_logprobs_for_loss(
        logprobs: torch.Tensor,
        *,
        logprob_type: str,
        single_action_dim: int,
    ) -> torch.Tensor:
        batch_size = logprobs.shape[0]
        if logprob_type == "token_level":
            return logprobs.reshape(batch_size, -1, single_action_dim)
        if logprob_type == "action_level":
            return logprobs.reshape(batch_size, -1, single_action_dim).sum(dim=-1)
        if logprob_type == "chunk_level":
            return logprobs.reshape(batch_size, -1, single_action_dim).sum(dim=[1, 2])
        raise ValueError(f"unsupported logprob_type: {logprob_type}")

    @staticmethod
    def _entropy_loss_mask(
        entropy: torch.Tensor,
        loss_mask: torch.Tensor | None,
        *,
        entropy_type: str,
    ) -> torch.Tensor | None:
        if loss_mask is None:
            return None
        if entropy_type != "token_level":
            return loss_mask
        mask = loss_mask
        if mask.ndim == entropy.ndim - 1:
            mask = mask.unsqueeze(-1)
        if mask.ndim == entropy.ndim and mask.shape[-1] == 1 and entropy.shape[-1] > 1:
            mask = mask.expand_as(entropy)
        return mask

    @Worker.timer("actor/compute_adv")
    def compute_advantages_and_returns(self) -> dict[str, torch.Tensor]:
        self._post_runtime_status("advantage_start", "computing advantages")
        try:
            batch = getattr(self, "rollout_batch", {}) or {}
            self._audit_record(
                "advantage_input",
                adv_type=str(self.cfg.algorithm.adv_type),
                reward_type=str(self.cfg.algorithm.reward_type),
                rewards=summarize_tensor(batch.get("rewards")),
                dones=summarize_tensor(batch.get("dones")),
                prev_values=summarize_tensor(batch.get("prev_values")),
                loss_mask=summarize_tensor(batch.get("loss_mask")),
            )
            if str(self.cfg.algorithm.adv_type).lower() != "grpo":
                if str(self.cfg.algorithm.adv_type).lower() == "gae":
                    metrics = self._compute_gae_advantages_and_returns()
                else:
                    metrics = super().compute_advantages_and_returns()
                self._audit_advantages_and_returns()
            else:
                batch = self.rollout_batch
                loss_mask = batch.get("loss_mask")
                if loss_mask is None:
                    metrics = super().compute_advantages_and_returns()
                    self._audit_advantages_and_returns()
                else:
                    self._assert_grpo_group_metadata_consistent(
                        batch,
                        group_size=int(self.cfg.algorithm.group_size),
                    )
                    advantages = _masked_grpo_embodied_advantages(
                        rewards=batch["rewards"],
                        dones=batch["dones"],
                        loss_mask=loss_mask,
                        group_size=int(self.cfg.algorithm.group_size),
                        reward_type=str(self.cfg.algorithm.reward_type),
                        valid_rollout_mask=batch.get("valid_rollout_mask"),
                    )
                    batch["advantages"] = advantages
                    self.rollout_batch = batch
                    self._audit_advantages_and_returns()
                    metrics = compute_rollout_metrics(self.rollout_batch)
        except Exception:
            self._post_runtime_status("advantage_failed", "advantage computation failed")
            raise
        self._post_runtime_status("advantage_end", "advantages ready")
        return metrics

    def _compute_gae_advantages_and_returns(self) -> dict[str, torch.Tensor]:
        batch = self.rollout_batch
        kwargs = {
            "task_type": self.cfg.runner.task_type,
            "adv_type": self.cfg.algorithm.adv_type,
            "rewards": batch["rewards"],
            "dones": batch["dones"],
            "values": batch.get("prev_values", None),
            "gamma": self.cfg.algorithm.get("gamma", 1),
            "gae_lambda": self.cfg.algorithm.get("gae_lambda", 1),
            "group_size": self.cfg.algorithm.get("group_size", 8),
            "reward_type": self.cfg.algorithm.reward_type,
            "loss_mask": batch.get("loss_mask", None),
            "loss_mask_sum": batch.get("loss_mask_sum", None),
            "normalize_advantages": False,
        }
        loss_mask = kwargs["loss_mask"]
        if loss_mask is None or bool(loss_mask.all()):
            advantages_and_returns = calculate_adv_and_returns(**kwargs)
        else:
            advantages_and_returns = self._compute_gae_on_executed_steps(**kwargs)
        batch.update(advantages_and_returns)
        if kwargs["loss_mask"] is not None:
            batch["loss_mask"] = kwargs["loss_mask"]
        if kwargs["loss_mask_sum"] is not None:
            batch["loss_mask_sum"] = kwargs["loss_mask_sum"]
        if bool(self.cfg.algorithm.get("normalize_advantages", True)):
            batch["advantages"], info = _safe_masked_normalize(
                batch["advantages"],
                batch.get("loss_mask"),
            )
            self._audit_record("safe_advantage_normalization", **info)
        self.rollout_batch = batch
        return compute_rollout_metrics(self.rollout_batch)

    @staticmethod
    def _compute_gae_on_executed_steps(**kwargs) -> dict[str, torch.Tensor]:
        """Pack executed transitions and preserve endpoint values in zero-TD-error padding."""
        inputs = preprocess_embodied_advantages_inputs(**kwargs)
        rewards, values, dones = (inputs[key] for key in ("rewards", "values", "dones"))
        mask = inputs["loss_mask"]
        chunk_size = inputs["chunk_size"]
        executed_counts = mask.cumsum(dim=0)
        lengths = executed_counts[-1]
        packed_steps = int(lengths.max())
        env_slots = torch.arange(rewards.shape[1], device=mask.device)
        steps, slots = mask.nonzero(as_tuple=True)
        packed_indices = executed_counts[steps, slots] - 1

        packed_values = values.new_zeros((packed_steps + 1, rewards.shape[1]))
        packed_values[packed_indices, slots] = values[steps, slots]
        last_step = torch.where(mask, torch.arange(rewards.shape[0], device=mask.device)[:, None], -1).amax(dim=0)
        endpoint = (last_step // chunk_size + 1) * chunk_size
        packed_values[lengths, env_slots] = values[endpoint, env_slots]

        packed_dones = dones.new_zeros(packed_values.shape)
        done_steps, done_slots = dones[1:].nonzero(as_tuple=True)
        packed_dones[executed_counts[done_steps, done_slots], done_slots] = True

        packed_rewards = packed_values[:-1].to(dtype=torch.promote_types(values.dtype, rewards.dtype)).clone()
        packed_rewards[packed_indices, slots] = rewards[steps, slots].to(packed_rewards)
        advantages, returns = get_adv_and_returns("gae")(
            rewards=packed_rewards, values=packed_values, dones=packed_dones,
            gamma=inputs["gamma"], gae_lambda=inputs["gae_lambda"], normalize_advantages=False,
        )
        aligned_advantages = advantages.new_zeros(rewards.shape)
        aligned_returns = returns.new_zeros(rewards.shape)
        aligned_advantages[steps, slots] = advantages[packed_indices, slots]
        aligned_returns[steps, slots] = returns[packed_indices, slots]
        return postprocess_embodied_advantages_outputs(
            aligned_advantages, num_chunk=inputs["num_chunk"], chunk_size=chunk_size, returns=aligned_returns,
        )

    def run_training(self):
        self._post_runtime_status("actor_update_start", "training actor")
        try:
            if self.is_weight_offloaded:
                self.load_param_and_grad(self.device)
            if self.is_optimizer_offloaded:
                self.load_optimizer(self.device)

            self.model.train()
            rollout_size = (
                self.rollout_batch["prev_logprobs"].shape[0]
                * self.rollout_batch["prev_logprobs"].shape[1]
            )
            generator = torch.Generator()
            generator.manual_seed(self.cfg.actor.seed + self._rank)
            shuffle_id = torch.randperm(rollout_size, generator=generator)

            with torch.no_grad():
                self.rollout_batch = process_nested_dict_for_train(
                    self.rollout_batch,
                    shuffle_id,
                )
                self.rollout_batch, compact_info = (
                    self._compact_rollout_batch_for_model_forward(self.rollout_batch)
                )
            self._audit_record("actor_train_batch_compacted", **compact_info)

            rollout_size = self.rollout_batch["prev_logprobs"].size(0)
            batch_size_per_rank = self.cfg.actor.global_batch_size // self._world_size
            assert rollout_size % batch_size_per_rank == 0, (
                f"{rollout_size} is not divisible by {batch_size_per_rank}"
            )
            metrics = {}
            update_epoch = self.cfg.algorithm.get("update_epoch", 1)
            for update_epoch_idx in range(update_epoch):
                rollout_dataloader_iter = split_dict_to_chunk(
                    self.rollout_batch,
                    rollout_size // batch_size_per_rank,
                )
                for global_batch_idx, train_global_batch in enumerate(
                    rollout_dataloader_iter
                ):
                    train_global_batch_size = train_global_batch["prev_logprobs"].shape[0]
                    assert (
                        train_global_batch_size
                        == self.cfg.actor.global_batch_size
                        // torch.distributed.get_world_size()
                    )
                    assert (
                        train_global_batch_size % self.cfg.actor.micro_batch_size == 0
                    ), f"{train_global_batch_size=}, {self.cfg.actor.micro_batch_size}"

                    train_micro_batch = split_dict_to_chunk(
                        train_global_batch,
                        train_global_batch_size // self.cfg.actor.micro_batch_size,
                    )

                    self.optimizer.zero_grad()
                    for idx, batch in enumerate(train_micro_batch):
                        self.train_micro_batch(
                            micro_batch=batch,
                            metrics=metrics,
                            is_last=(idx + 1) == self.gradient_accumulation,
                            update_epoch_index=update_epoch_idx,
                            global_batch_index=global_batch_idx,
                            micro_batch_index=idx,
                        )
                        train_micro_batch[idx] = None
                        del batch

                    self.torch_platform.empty_cache()

                    grad_norm, lr_list = self.optimizer_step()
                    data = {
                        "actor/grad_norm": grad_norm,
                        "actor/lr": lr_list[0],
                    }
                    if len(lr_list) > 1:
                        data["critic/lr"] = lr_list[1]
                    append_to_dict(metrics, data)

            self.lr_scheduler.step()
            self.optimizer.zero_grad()
            clear_memory()
            metrics = _mean_metric_values(metrics)
            metrics = all_reduce_dict(
                metrics,
                op=torch.distributed.ReduceOp.AVG,
            )
        except Exception:
            self._post_runtime_status("actor_update_failed", "actor training failed")
            raise
        self._post_runtime_status("actor_update_end", "actor update complete")
        return metrics

    def _audit_advantages_and_returns(self) -> None:
        batch = getattr(self, "rollout_batch", {}) or {}
        loss_mask = batch.get("loss_mask")
        valid_rollout_mask = batch.get("valid_rollout_mask")
        self._audit_record(
            "advantages_computed",
            reward_type=str(getattr(self.cfg.algorithm, "reward_type", "")),
            adv_type=str(getattr(self.cfg.algorithm, "adv_type", "")),
            rewards=summarize_tensor(batch.get("rewards")),
            advantages=summarize_tensor(batch.get("advantages")),
            returns=summarize_tensor(batch.get("returns")),
            dones=summarize_tensor(batch.get("dones")),
            loss_mask=summarize_tensor(loss_mask),
            loss_mask_valid_count=int(loss_mask.to(dtype=torch.bool).sum().item())
            if isinstance(loss_mask, torch.Tensor)
            else 0,
            valid_rollout_mask=summarize_tensor(valid_rollout_mask)
            if valid_rollout_mask is not None
            else None,
            valid_rollout_count=int(valid_rollout_mask.to(dtype=torch.bool).sum().item())
            if isinstance(valid_rollout_mask, torch.Tensor)
            else None,
        )

    @staticmethod
    def _filter_batch_rows(value: Any, keep: torch.Tensor, row_count: int) -> Any:
        if isinstance(value, torch.Tensor):
            if value.ndim > 0 and int(value.shape[0]) == int(row_count):
                return value[keep].contiguous()
            return value
        if isinstance(value, dict):
            return {
                key: EnactiveOnPolicyActor._filter_batch_rows(child, keep, row_count)
                for key, child in value.items()
            }
        return value

    @staticmethod
    def _index_batch_rows(value: Any, order: torch.Tensor, row_count: int) -> Any:
        if isinstance(value, torch.Tensor):
            if value.ndim > 0 and int(value.shape[0]) == int(row_count):
                return value[order].contiguous()
            return value
        if isinstance(value, dict):
            return {
                key: EnactiveOnPolicyActor._index_batch_rows(child, order, row_count)
                for key, child in value.items()
            }
        return value

    @staticmethod
    def _append_zero_loss_rows(
        value: Any,
        source_indices: torch.Tensor,
        row_count: int,
        *,
        key_path: str,
    ) -> Any:
        if isinstance(value, torch.Tensor):
            if value.ndim == 0 or int(value.shape[0]) != int(row_count):
                return value
            extra = value[source_indices].clone()
            if key_path == "loss_mask" or key_path.startswith("loss_mask."):
                extra.zero_()
            elif key_path == "loss_mask_sum" or key_path.startswith("loss_mask_sum."):
                extra.fill_(1)
            elif key_path == "valid_rollout_mask" or key_path.startswith(
                "valid_rollout_mask."
            ):
                extra.zero_()
            return torch.cat([value, extra], dim=0).contiguous()
        if isinstance(value, dict):
            return {
                key: EnactiveOnPolicyActor._append_zero_loss_rows(
                    child,
                    source_indices,
                    row_count,
                    key_path=f"{key_path}.{key}" if key_path else key,
                )
                for key, child in value.items()
            }
        return value

    @staticmethod
    def _balanced_train_row_order(
        *,
        valid_rows: int,
        pad_rows: int,
        micro_batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        total_rows = int(valid_rows) + int(pad_rows)
        if total_rows <= 0:
            return torch.empty((0,), dtype=torch.long, device=device), {
                "microbatch_count": 0,
                "empty_microbatches_after_packing": 0,
            }
        micro_batch_size = max(1, int(micro_batch_size or total_rows))
        if total_rows % micro_batch_size:
            micro_batch_size = total_rows
        microbatch_count = max(1, total_rows // micro_batch_size)
        buckets: list[list[int]] = [[] for _ in range(microbatch_count)]
        for row_index in range(int(valid_rows)):
            buckets[row_index % microbatch_count].append(row_index)
        next_pad_index = int(valid_rows)
        for bucket in buckets:
            while len(bucket) < micro_batch_size and next_pad_index < total_rows:
                bucket.append(next_pad_index)
                next_pad_index += 1
        order = [row_index for bucket in buckets for row_index in bucket]
        empty_microbatches = sum(
            not any(row_index < int(valid_rows) for row_index in bucket)
            for bucket in buckets
        )
        return torch.tensor(order, dtype=torch.long, device=device), {
            "microbatch_count": microbatch_count,
            "empty_microbatches_after_packing": empty_microbatches,
        }

    def _actor_micro_batch_size(self) -> int:
        actor_cfg = getattr(getattr(self, "cfg", None), "actor", None)
        value = getattr(actor_cfg, "micro_batch_size", None)
        if value is None and hasattr(actor_cfg, "get"):
            value = actor_cfg.get("micro_batch_size", None)
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def _compact_rollout_batch_for_model_forward(
        self,
        batch: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, int]]:
        loss_mask = batch.get("loss_mask")
        prev_logprobs = batch.get("prev_logprobs")
        if not isinstance(loss_mask, torch.Tensor) or not isinstance(
            prev_logprobs,
            torch.Tensor,
        ):
            return batch, {
                "row_count_before": 0,
                "valid_rows": 0,
                "filtered_rows": 0,
                "zero_loss_pad_rows": 0,
                "zero_loss_pad_ratio": 0.0,
                "row_count_after": 0,
                "batch_size_per_rank": self._train_batch_size_per_rank(),
            }
        row_count = int(prev_logprobs.shape[0])
        if row_count <= 0:
            return batch, {
                "row_count_before": 0,
                "valid_rows": 0,
                "filtered_rows": 0,
                "zero_loss_pad_rows": 0,
                "zero_loss_pad_ratio": 0.0,
                "row_count_after": 0,
                "batch_size_per_rank": self._train_batch_size_per_rank(),
            }
        active = loss_mask.reshape(row_count, -1).to(dtype=torch.bool).any(dim=1)
        valid_rows = int(active.sum().item())
        target_rows = valid_rows
        if self._world_size > 1:
            row_bounds = torch.tensor(
                [valid_rows, -valid_rows], dtype=torch.int64, device=self.torch_platform.current_device(),
            )
            torch.distributed.all_reduce(row_bounds, op=torch.distributed.ReduceOp.MAX)
            target_rows, negative_min_rows = row_bounds.tolist()
            if negative_min_rows == 0:
                raise RuntimeError("Enactive actor received no valid rollout rows on at least one rank")
        if valid_rows <= 0:
            raise RuntimeError("Enactive actor received no valid rollout rows for training")
        compacted = self._filter_batch_rows(batch, active, row_count)
        batch_size_per_rank = self._train_batch_size_per_rank()
        while target_rows % batch_size_per_rank:
            target_rows += 1
        pad_rows = target_rows - valid_rows
        if pad_rows > 0:
            source_indices = torch.arange(pad_rows, device=active.device) % valid_rows
            compacted = {
                key: self._append_zero_loss_rows(
                    value,
                    source_indices,
                    valid_rows,
                    key_path=key,
                )
                for key, value in compacted.items()
            }
        order, packing_info = self._balanced_train_row_order(
            valid_rows=valid_rows,
            pad_rows=pad_rows,
            micro_batch_size=self._actor_micro_batch_size(),
            device=active.device,
        )
        if int(order.numel()) == target_rows:
            compacted = {
                key: self._index_batch_rows(value, order, target_rows)
                for key, value in compacted.items()
            }
        return compacted, {
            "row_count_before": row_count,
            "valid_rows": valid_rows,
            "filtered_rows": row_count - valid_rows,
            "zero_loss_pad_rows": pad_rows,
            "zero_loss_pad_ratio": float(pad_rows / target_rows) if target_rows else 0.0,
            "row_count_after": target_rows,
            "batch_size_per_rank": batch_size_per_rank,
            **packing_info,
        }

    def train_micro_batch(
        self,
        micro_batch: dict[str, torch.Tensor],
        metrics: dict[str, list[float]],
        *,
        is_last: bool,
        update_epoch_index: int | None = None,
        global_batch_index: int | None = None,
        micro_batch_index: int | None = None,
    ) -> None:
        micro_batch = put_tensor_device(micro_batch, self.device)
        backward_ctx = self.before_micro_batch(self.model, is_last_micro_batch=is_last)
        advantages = micro_batch["advantages"]
        advantages, advantage_clip_info = _clip_advantages_for_loss(
            advantages,
            clip=float(self.cfg.algorithm.get("advantage_clip", 0.0) or 0.0),
        )
        if advantage_clip_info.get("applied"):
            self._audit_record(
                "policy_advantage_clipped",
                optimizer_steps=int(getattr(self, "optimizer_steps", 0)),
                update_epoch_index=update_epoch_index,
                global_batch_index=global_batch_index,
                micro_batch_index=micro_batch_index,
                **advantage_clip_info,
                raw_advantages=summarize_tensor(micro_batch["advantages"]),
                clipped_advantages=summarize_tensor(advantages),
            )
        prev_logprobs = micro_batch["prev_logprobs"]
        returns = micro_batch.get("returns", None)
        prev_values = micro_batch.get("prev_values", None)
        loss_mask = micro_batch.get("loss_mask", None)
        loss_mask_sum = micro_batch.get("loss_mask_sum", None)
        forward_inputs = micro_batch.get("forward_inputs", None)
        compute_values = self.cfg.algorithm.adv_type == "gae"
        with self.amp_context:
            output_dict = self.model(
                forward_inputs=forward_inputs,
                compute_logprobs=True,
                compute_entropy=bool(self.cfg.algorithm.get("calculate_entropy", False)),
                compute_values=compute_values,
                use_cache=False,
            )
        kl_beta = float(getattr(self, "kl_beta", self.cfg.algorithm.get("kl_beta", 0.0)))
        kl_penalty_type = str(
            getattr(
                self,
                "kl_penalty_type",
                self.cfg.algorithm.get("kl_penalty_type", "kl"),
            )
        )
        calculate_entropy_loss = bool(
            getattr(
                self,
                "calculate_entropy_loss",
                self.cfg.algorithm.get("entropy_bonus", 0.0) != 0.0,
            )
        )
        ref_logprobs = None
        if kl_beta > 0:
            ref_policy_state_dict = getattr(self, "ref_policy_state_dict", None)
            if ref_policy_state_dict is None:
                raise RuntimeError("kl_beta > 0 requires an initialized reference policy state dict")
            with torch.no_grad(), cpu_weight_swap(
                self.model,
                ref_policy_state_dict,
                getattr(self, "offload_model_buffer", False),
            ):
                ref_logprobs = self.model(
                    forward_inputs=forward_inputs,
                    compute_logprobs=True,
                    compute_entropy=False,
                    compute_values=False,
                    use_cache=False,
                )["logprobs"].detach()

        policy_advantages, advantage_filter_info = filter_policy_advantages_for_loss(
            advantages,
            loss_mask,
            mode=self.cfg.algorithm.get("policy_advantage_filter", "none"),
            min_advantage=float(
                self.cfg.algorithm.get("policy_advantage_min", 0.0)
            ),
        )
        if advantage_filter_info.get("applied"):
            self._audit_record(
                "policy_advantage_filter",
                optimizer_steps=int(getattr(self, "optimizer_steps", 0)),
                update_epoch_index=update_epoch_index,
                global_batch_index=global_batch_index,
                micro_batch_index=micro_batch_index,
                **advantage_filter_info,
                raw_advantages=summarize_tensor(advantages),
                policy_advantages=summarize_tensor(policy_advantages),
            )

        loss_kwargs = {
            "loss_type": self.cfg.algorithm.loss_type,
            "logprob_type": self.cfg.algorithm.logprob_type,
            "reward_type": self.cfg.algorithm.reward_type,
            "single_action_dim": self.cfg.actor.model.get("action_dim", 7),
            "logprobs": output_dict["logprobs"],
            "values": output_dict.get("values", None),
            "old_logprobs": prev_logprobs,
            "advantages": policy_advantages,
            "returns": returns,
            "prev_values": prev_values,
            "clip_ratio_high": self.cfg.algorithm.clip_ratio_high,
            "clip_ratio_low": self.cfg.algorithm.clip_ratio_low,
            "value_clip": self.cfg.algorithm.get("value_clip", None),
            "huber_delta": self.cfg.algorithm.get("huber_delta", None),
            "loss_mask": loss_mask,
            "loss_mask_sum": loss_mask_sum,
            "max_episode_steps": self.cfg.env.train.max_episode_steps,
            "task_type": self.cfg.runner.task_type,
            "critic_warmup": self.optimizer_steps < self.critic_warmup_steps,
        }
        if self.cfg.algorithm.get("clip_log_ratio_min") is not None:
            loss_kwargs["clip_log_ratio_min"] = self.cfg.algorithm.clip_log_ratio_min
        if self.cfg.algorithm.get("clip_log_ratio_max") is not None:
            loss_kwargs["clip_log_ratio_max"] = self.cfg.algorithm.clip_log_ratio_max

        loss, metrics_data = _policy_loss(**loss_kwargs)
        metrics_data.update(
            self._summarize_raw_policy_drift(
                logprobs=output_dict["logprobs"],
                old_logprobs=prev_logprobs,
                loss_mask=loss_mask,
            )
        )
        metrics_data.update(
            self._summarize_ppo_clip_fraction(
                logprobs=output_dict["logprobs"],
                old_logprobs=prev_logprobs,
                loss_mask=loss_mask,
                clip_ratio_low=float(self.cfg.algorithm.clip_ratio_low),
                clip_ratio_high=float(self.cfg.algorithm.clip_ratio_high),
            )
        )
        if advantage_clip_info.get("applied"):
            metrics_data["actor/advantage_clip_fraction"] = float(
                advantage_clip_info["clipped_fraction"]
            )
        if advantage_filter_info.get("applied"):
            metrics_data["actor/policy_advantage_active_fraction"] = float(
                advantage_filter_info["active_fraction"]
            )
            metrics_data["actor/policy_advantage_active_count"] = float(
                advantage_filter_info["active_count"]
            )
        if (
            compute_values
            and isinstance(returns, torch.Tensor)
            and isinstance(output_dict.get("values"), torch.Tensor)
        ):
            self._audit_record(
                "ppo_value_microbatch_audit",
                optimizer_steps=int(getattr(self, "optimizer_steps", 0)),
                update_epoch_index=update_epoch_index,
                global_batch_index=global_batch_index,
                micro_batch_index=micro_batch_index,
                micro_batch_size=int(prev_logprobs.shape[0]),
                **self._summarize_ppo_value_microbatch(
                    returns=returns,
                    values=output_dict["values"],
                    loss_mask=loss_mask,
                    metrics_data=metrics_data,
                ),
            )
        entropy_loss = torch.tensor(0.0, device=Worker.torch_platform.current_device())
        if bool(self.cfg.algorithm.get("calculate_entropy", False)) and not loss_kwargs["critic_warmup"]:
            entropy = reshape_entropy(
                output_dict["entropy"],
                entropy_type=self.cfg.algorithm.entropy_type,
                action_dim=self.cfg.actor.model.get("action_dim", 7),
                batch_size=output_dict["logprobs"].shape[0],
            )
            entropy_mask = self._entropy_loss_mask(
                entropy,
                loss_mask,
                entropy_type=str(self.cfg.algorithm.entropy_type),
            )
            entropy_loss = masked_mean(entropy, mask=entropy_mask)
            if calculate_entropy_loss:
                loss -= self.cfg.algorithm.entropy_bonus * entropy_loss
        metrics_data["actor/entropy_loss"] = entropy_loss.detach().item()

        kl_loss = torch.tensor(0.0, device=Worker.torch_platform.current_device())
        if kl_beta > 0 and ref_logprobs is not None:
            logprob_type = str(self.cfg.algorithm.logprob_type)
            single_action_dim = int(self.cfg.actor.model.get("action_dim", 7))
            current_logprobs = self._aggregate_logprobs_for_loss(
                output_dict["logprobs"],
                logprob_type=logprob_type,
                single_action_dim=single_action_dim,
            )
            reference_logprobs = self._aggregate_logprobs_for_loss(
                ref_logprobs,
                logprob_type=logprob_type,
                single_action_dim=single_action_dim,
            )
            kld = kl_penalty(current_logprobs, reference_logprobs, kl_penalty_type)
            kl_mask = loss_mask
            if logprob_type == "token_level" and kl_mask is not None:
                kl_mask = kl_mask.unsqueeze(-1)
            kl_loss = masked_mean(kld, mask=kl_mask)
            loss = loss + kl_loss * kl_beta
        metrics_data["actor/kl_loss"] = kl_loss.detach().item()

        skip_reason = self._policy_update_skip_reason(
            metrics_data,
            advantage_filter_info=advantage_filter_info,
        )
        if skip_reason is not None:
            safe_loss_kwargs = dict(loss_kwargs)
            safe_loss_kwargs["advantages"] = torch.zeros_like(policy_advantages)
            safe_loss, _safe_metrics = _policy_loss(**safe_loss_kwargs)
            self._audit_record(
                "policy_update_microbatch_skipped",
                optimizer_steps=int(getattr(self, "optimizer_steps", 0)),
                update_epoch_index=update_epoch_index,
                global_batch_index=global_batch_index,
                micro_batch_index=micro_batch_index,
                **skip_reason,
            )
            metrics_data["actor/policy_update_skipped"] = 1.0
            metrics_data["actor/policy_update_skip_value"] = float(skip_reason["value"])
            metrics_data[f"actor/policy_update_skip/{skip_reason['reason']}"] = 1.0
            loss = safe_loss + kl_loss * kl_beta
        else:
            metrics_data["actor/policy_update_skipped"] = 0.0

        loss /= self.gradient_accumulation
        with backward_ctx:
            self.grad_scaler.scale(loss).backward()
        metrics_data["actor/total_loss"] = loss.detach().item()
        append_to_dict(metrics, metrics_data)


