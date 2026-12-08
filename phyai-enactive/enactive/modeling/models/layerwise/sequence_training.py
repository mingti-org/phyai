from __future__ import annotations

from collections.abc import Mapping
import math

import torch


_SEQUENCE_GLOBAL_FORWARD_KEYS = frozenset({
    "bridge_branch_consistency_loss_weight", "bridge_diversity_loss_weight",
    "compute_lm_loss", "generator_prompt_only", "infer_generate", "memory_bypass",
    "return_lm_logits", "run_generator", "visual_memory_global_step",
})


class EpisodeSequenceBackwardAdapter:
    """Episode recurrence; the Trainer owns preparation, global counts and optimizer."""

    is_episode_sequence = True

    def __init__(self, *, teacher=None, distillation_weight: float = 0.0, action_loss_weight: float = 1.0,
                 representation_loss_weight: float = 0.0):
        if not math.isfinite(action_loss_weight) or action_loss_weight < 0:
            raise ValueError("action_loss_weight must be finite and nonnegative")
        self.action_loss_weight = float(action_loss_weight)
        if not math.isfinite(representation_loss_weight) or representation_loss_weight < 0:
            raise ValueError("representation_loss_weight must be finite and nonnegative")
        self.representation_loss_weight = float(representation_loss_weight)
        if not math.isfinite(distillation_weight) or distillation_weight < 0:
            raise ValueError("distillation_weight must be nonnegative")
        if teacher is None and distillation_weight:
            raise ValueError("distillation requires a frozen teacher")
        self.teacher = teacher
        self.distillation_weight = float(distillation_weight)
        if teacher is not None:
            teacher.requires_grad_(False)
            teacher.eval()

    def __call__(self, *, model, inputs, forward_step, backward_fragment,
                 prepare_step=None, teacher_forward=None):
        return self._run(
            model=model, inputs=inputs, forward_step=forward_step,
            backward_fragment=backward_fragment, prepare_step=prepare_step,
            teacher_forward=teacher_forward,
        )

    def evaluate(self, *, model, inputs, forward_step, prepare_step=None, teacher_forward=None):
        with torch.no_grad():
            return self._run(
                model=model, inputs=inputs, forward_step=forward_step,
                backward_fragment=None, prepare_step=prepare_step, teacher_forward=teacher_forward,
            )

    def _run(self, *, model, inputs, forward_step, backward_fragment, prepare_step, teacher_forward):
        training = backward_fragment is not None
        allowed = _SEQUENCE_GLOBAL_FORWARD_KEYS | {
            "sequence_steps", "teacher_sequence_steps", "step_mask", "action_loss_mask",
            "sequence_tbptt_segment_length", "sequence_sample_meta", "sequence_noise",
            "sequence_time", "sequence_global_valid_count",
        }
        unsupported = sorted(set(inputs) - allowed)
        if unsupported:
            raise TypeError(f"trajectory sequence adapter does not accept top-level single-step payloads: {unsupported}")
        steps = inputs.get("sequence_steps")
        if not isinstance(steps, (list, tuple)) or not steps:
            raise ValueError("sequence_steps must be a non-empty list")
        mask = inputs.get("step_mask")
        loss_mask = inputs.get("action_loss_mask")
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.ndim != 2:
            raise ValueError("step_mask must be bool [B,T]")
        if not isinstance(loss_mask, torch.Tensor) or loss_mask.dtype != torch.bool or not torch.equal(mask, loss_mask):
            raise ValueError("full episode training supervises every valid timestep")
        batch_size, sequence_length = mask.shape
        if sequence_length != len(steps) or batch_size == 0:
            raise ValueError("sequence steps and masks disagree")
        if bool((mask[:, 1:] & ~mask[:, :-1]).any()):
            raise ValueError("sequence padding must be a trailing suffix")
        segment_length = inputs.get("sequence_tbptt_segment_length")
        if isinstance(segment_length, bool) or not isinstance(segment_length, int) or segment_length <= 0:
            raise ValueError("sequence_tbptt_segment_length must be positive")
        if inputs.get("compute_lm_loss", True) or not inputs.get("run_generator", True):
            raise ValueError("trajectory sequence training requires the generator forward without language loss")
        if inputs.get("memory_bypass", False):
            raise ValueError("sequence training cannot bypass memory")
        core = self._unwrap_model(model)
        action_shape, action_device = self._validate_sequence_actions(steps)
        if action_shape[0] != batch_size:
            raise ValueError("sequence action batch and step_mask disagree")
        for name, per_shape in (("sequence_noise", action_shape), ("sequence_time", (batch_size,))):
            self._validate_sequence_value_contract(
                name, inputs.get(name), sequence_length=sequence_length,
                per_step_shape=per_shape, device=action_device,
            )
        parameter = next(core.parameters(), None)
        device = parameter.device if parameter is not None else action_device
        mask = mask.to(device)
        count = mask.sum().float()
        denominator = torch.as_tensor(inputs.get("sequence_global_valid_count", count),
                                      device=device, dtype=torch.float32)
        if denominator.numel() != 1 or denominator.item() <= 0:
            raise ValueError("sequence update requires positive global valid timestep count")
        state = None  # The first wrapped forward initializes learned fast weights.
        position = torch.zeros(batch_size, device=device, dtype=torch.long)
        total_sum = torch.zeros((), device=device)
        fm_sum = torch.zeros_like(total_sum)
        kd_sum = torch.zeros_like(total_sum)
        representation_sum = torch.zeros_like(total_sum)
        episode_sums = torch.zeros(batch_size, 3, device=device, dtype=torch.float64)
        fragments = 0
        teacher_steps = inputs.get("teacher_sequence_steps")
        if self.teacher is not None:
            self.teacher.eval()
            if not isinstance(teacher_steps, (list, tuple)) or len(teacher_steps) != sequence_length:
                raise ValueError("distillation needs matching teacher_sequence_steps")
            if teacher_forward is None:
                raise ValueError("distillation needs teacher_forward")
        shared = {key: inputs[key] for key in _SEQUENCE_GLOBAL_FORWARD_KEYS if key in inputs}
        for start in range(0, sequence_length, segment_length):
            end = min(sequence_length, start + segment_length)
            fragment = None
            for timestep in range(start, end):
                step = dict(steps[timestep])
                if prepare_step is not None:
                    step = prepare_step(step)
                active = mask[:, timestep]
                noise = self._sequence_value(inputs.get("sequence_noise"), timestep, sequence_length=sequence_length)
                time = self._sequence_value(inputs.get("sequence_time"), timestep, sequence_length=sequence_length)
                if self.teacher is not None:
                    from .action_flow.policy_distillation import shared_flow_query
                    noise, time = shared_flow_query(core, step, noise=noise, time=time)
                step.update(shared)
                step.update(
                    noise=noise, time=time, memory_state=state,
                    memory_active_mask=active, memory_temporal_position=position,
                    memory_create_graph=training, action_loss_sample_mask=active,
                    return_loss_per_sample=True,
                    return_pred_velocity=self.teacher is not None,
                )
                _, outputs = forward_step(step)
                per_sample = outputs.get("loss_action_per_sample")
                if not isinstance(per_sample, torch.Tensor) or per_sample.shape != (batch_size,):
                    raise ValueError("sequence forward requires live loss_action_per_sample [B]")
                per_total = outputs.get("loss_per_sample", per_sample)
                if not isinstance(per_total, torch.Tensor) or per_total.shape != (batch_size,):
                    raise ValueError("sequence forward requires loss_per_sample [B]")
                per_auxiliary = per_total.float() - per_sample.float()
                per_representation = outputs.get("loss_representation_per_sample")
                if per_representation is not None:
                    if not isinstance(per_representation, torch.Tensor) or per_representation.shape != (batch_size,):
                        raise ValueError("sequence representation objective requires loss_representation_per_sample [B]")
                    per_auxiliary = per_auxiliary + (self.representation_loss_weight - 1.0) * per_representation.float()
                    representation_sum += (per_representation.detach().float() * active).sum()
                elif self.representation_loss_weight > 0:
                    raise ValueError("Representation objective requires model.forward loss_representation_per_sample")
                current_fm = (per_sample.float() * active).sum()
                current_kd = torch.zeros_like(current_fm)
                per_kd = torch.zeros_like(per_sample, dtype=torch.float32)
                if self.teacher is not None:
                    from .action_flow.policy_distillation import masked_velocity_distillation
                    with torch.no_grad():
                        teacher_output = teacher_forward(
                            self.teacher, dict(teacher_steps[timestep]), noise=noise, time=time,
                        )
                    per_kd = masked_velocity_distillation(
                        outputs["pred_velocity"], teacher_output["pred_velocity"],
                        step["action_input"]["action_mask"],
                    )
                    current_kd = (per_kd * active).sum()
                current = (
                    self.action_loss_weight * current_fm + (per_auxiliary * active).sum()
                    + self.distillation_weight * current_kd
                )
                episode_sums[:, 1] += (per_sample.detach().double() * active)
                episode_sums[:, 2] += (per_kd.detach().double() * active)
                episode_sums[:, 0] += (
                    (self.action_loss_weight * per_sample.detach().double() + per_auxiliary.detach().double()
                     + self.distillation_weight * per_kd.detach().double()) * active
                )
                fragment = current if fragment is None else fragment + current
                total_sum = total_sum + current.detach()
                fm_sum = fm_sum + current_fm.detach()
                kd_sum = kd_sum + current_kd.detach()
                state = outputs["memory_state"]
                position = position + active.long()
                del outputs, step
            if training:
                # Connect every trainable parameter on inactive ranks as well.
                fragment = fragment + self._zero_gradient_anchor(model, device=device)
                backward_fragment(fragment / denominator, final_fragment=end == sequence_length)
            state = state.detached()
            fragments += 1
        local_den = count.clamp_min(1)
        return {
            "loss": total_sum / local_den, "loss_action": fm_sum / local_den,
            "loss_distillation": kd_sum / local_den, "memory_state": state,
            "loss_representation": representation_sum / local_den,
            "sequence_loss_sum": total_sum, "sequence_fm_sum": fm_sum,
            "sequence_kd_sum": kd_sum, "sequence_valid_count": count,
            "sequence_episode_statistics": torch.cat(
                (episode_sums, mask.sum(dim=1, keepdim=True).double()), dim=1,
            ),
            "metric_environment_timesteps": count, "metric_query_timesteps": count,
            "metric_trajectory_batch": count.new_tensor(batch_size),
            "metric_backward_fragments": count.new_tensor(fragments),
        }

    @staticmethod
    def _unwrap_model(model):
        return getattr(model, "module", model)

    @staticmethod
    def _zero_gradient_anchor(model, *, device):
        anchor = torch.zeros((), device=device)
        for parameter in model.parameters():
            if parameter.requires_grad and parameter.numel():
                anchor = anchor + parameter.reshape(-1)[0].float() * 0
        return anchor

    @staticmethod
    def _validate_sequence_actions(sequence_steps) -> tuple[tuple[int, int, int], torch.device]:
        expected_shape: tuple[int, int, int] | None = None
        expected_dtype: torch.dtype | None = None
        expected_device: torch.device | None = None
        for timestep, step_batch in enumerate(sequence_steps):
            if not isinstance(step_batch, Mapping):
                raise TypeError(f"sequence_steps[{timestep}] must be a mapping")
            action_input = step_batch.get("action_input")
            action = action_input.get("action") if isinstance(action_input, Mapping) else step_batch.get("actions")
            if not isinstance(action, torch.Tensor):
                raise TypeError(f"sequence_steps[{timestep}] action_input.action must be a tensor")
            if action.ndim != 3:
                raise ValueError(
                    f"sequence_steps[{timestep}] action_input.action must have shape [B, H, D], "
                    f"got {tuple(action.shape)}"
                )
            if not action.is_floating_point():
                raise TypeError(f"sequence_steps[{timestep}] action_input.action must be floating point")
            shape = tuple(int(size) for size in action.shape)
            if expected_shape is None:
                if any(size <= 0 for size in shape):
                    raise ValueError("sequence action_input.action dimensions must be positive")
                expected_shape = shape
                expected_dtype = action.dtype
                expected_device = action.device
                continue
            if shape != expected_shape:
                raise ValueError(f"sequence_steps[{timestep}] action shape must be {expected_shape}, got {shape}")
            if action.dtype != expected_dtype:
                raise TypeError(f"sequence_steps[{timestep}] action dtype must be {expected_dtype}, got {action.dtype}")
            if action.device != expected_device:
                raise ValueError(
                    f"sequence_steps[{timestep}] action device must be {expected_device}, got {action.device}"
                )
        assert expected_shape is not None and expected_dtype is not None and expected_device is not None
        return expected_shape, expected_device

    @staticmethod
    def _validate_sequence_value_contract(
        name: str,
        value,
        *,
        sequence_length: int,
        per_step_shape: tuple[int, ...],
        device: torch.device,
    ) -> None:
        if value is None:
            return
        if isinstance(value, (list, tuple)):
            if len(value) != sequence_length:
                raise ValueError(f"{name} list must contain {sequence_length} timesteps")
            values = value
        else:
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{name} must be a tensor or a per-timestep tensor list")
            expected_packed_shape = (per_step_shape[0], sequence_length, *per_step_shape[1:])
            if tuple(value.shape) != expected_packed_shape:
                raise ValueError(f"{name} must have shape {expected_packed_shape}, got {tuple(value.shape)}")
            values = (value,)
        for timestep, item in enumerate(values):
            if not isinstance(item, torch.Tensor):
                raise TypeError(f"{name}[{timestep}] must be a tensor")
            expected_shape = (
                (per_step_shape[0], sequence_length, *per_step_shape[1:])
                if not isinstance(value, (list, tuple))
                else per_step_shape
            )
            if tuple(item.shape) != expected_shape:
                raise ValueError(f"{name}[{timestep}] must have shape {expected_shape}, got {tuple(item.shape)}")
            if not item.is_floating_point():
                raise TypeError(f"{name}[{timestep}] must use a floating dtype, got {item.dtype}")
            if item.device != device:
                raise ValueError(f"{name}[{timestep}] must use action device {device}, got {item.device}")

    @staticmethod
    def _sequence_value(value, timestep: int, *, sequence_length: int):
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            if len(value) != sequence_length:
                raise ValueError(f"sequence value list must contain {sequence_length} timesteps")
            return value[timestep]
        if not isinstance(value, torch.Tensor) or value.ndim < 2:
            raise TypeError("sequence noise/time must be a tensor with a timestep axis")
        if value.shape[1] != sequence_length:
            raise ValueError(f"sequence value timestep axis must be {sequence_length}, got {value.shape[1]}")
        return value[:, timestep]
