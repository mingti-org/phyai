"""Flow-query and loss contracts for frozen history-teacher distillation."""
from __future__ import annotations

import torch


def shared_flow_query(model, step, *, noise=None, time=None):
    flow = model.generator.flow_model
    actions = step["action_input"]["action"]
    if noise is None:
        noise = flow.sample_noise(
            step.get("flow_noise_seeds"), shape=actions.shape, device=actions.device,
        ) * float(getattr(flow.config, "training_noise_std", 1.0))
    if time is None:
        time = flow.sample_time(
            step.get("flow_time_seeds"), batch_size=actions.shape[0],
            device=actions.device, dtype=torch.float32,
        )
    return noise, time


def masked_velocity_distillation(student, teacher, action_mask):
    if student.shape != teacher.shape or student.shape != action_mask.shape:
        raise ValueError("Teacher/Student velocity and action mask shapes must agree")
    mask = action_mask.to(device=student.device, dtype=torch.float32)
    terms = (student.float() - teacher.detach().float()).square() * mask
    return terms.sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp_min(1)
