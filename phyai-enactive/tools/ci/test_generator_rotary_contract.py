"""Supported generator rotary paths match a real-valued rotation oracle."""
from __future__ import annotations

import torch

from enactive.modeling.models.generator.causal_video_dit import causal_rope_action_apply
from enactive.modeling.models.generator.wan_layers import rope_action_apply, rope_apply, rope_params


def _rotate(x, angles):
    pairs = x.double().reshape(*x.shape[:-1], -1, 2)
    real, imag = pairs.unbind(-1)
    angle = angles[None, :, None, :]
    return torch.stack((real * angle.cos() - imag * angle.sin(), real * angle.sin() + imag * angle.cos()), -1).flatten(-2)


def test_rotary_application_preserves_existing_polar_numerics():
    x = torch.randn(2, 3, 2, 4)
    frequencies = rope_params(3, 4)
    angles = torch.arange(3).double()[:, None] * torch.tensor([1., .01], dtype=torch.float64)
    torch.testing.assert_close(rope_apply(x, frequencies[:, None]), _rotate(x, angles))


def test_rotary_action_registers_use_distinct_action_and_state_positions():
    x = torch.randn(1, 5, 2, 4)
    video = rope_params(2, 4)
    actions = rope_params(8, 4, theta=400)
    states = rope_params(4, 4, theta=100)
    actual = rope_action_apply(x, video[:, None], actions, states, 3, 2, 1)
    angles = torch.cat((torch.angle(video), torch.angle(actions[:2]), torch.angle(states[:1])))
    torch.testing.assert_close(actual, _rotate(x, angles))
    causal = causal_rope_action_apply(x, video[:, None], actions, states, 3, 2, 1, 1)
    causal_angles = torch.cat((torch.angle(video), torch.angle(actions[2:4]), torch.angle(states[1:2])))
    torch.testing.assert_close(causal, _rotate(x, causal_angles))
