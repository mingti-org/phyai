from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
from transformers import BatchFeature

from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.common.flow_matching_state import initialize_flow_matching_state
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator


def build_fake_pi_flow(
    config: FlowmatchingGeneratorConfig | SimpleNamespace,
    *,
    captures: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    inference: bool = False,
    weight: torch.Tensor | None = None,
) -> LayerwiseFlowMatchingGenerator:
    """Build a small real Pi flow wrapper for deterministic CI contracts."""

    flow = object.__new__(LayerwiseFlowMatchingGenerator)
    nn.Module.__init__(flow)
    flow.config = config
    flow.generator_memory = None
    initialize_flow_matching_state(flow)
    flow.num_inference_timesteps = 1
    flow._ensure_bound = lambda: None
    flow._get_und_context = lambda condition: condition["pi_und_context"]
    flow._get_und_ar_mask = lambda condition: None
    flow._trajectory_mode = lambda: "absolute"

    def build_action_gen(noisy_actions: torch.Tensor, token_time: torch.Tensor):
        if captures is not None:
            captures.append((noisy_actions.detach().clone(), token_time.detach().clone()))
        return noisy_actions, token_time

    flow._build_action_gen = build_action_gen
    flow._build_gen_tokens = lambda und_context, state, action_features, generator_memory_context=None: (
        action_features,
        torch.ones(action_features.shape[:2], dtype=torch.bool),
        torch.zeros(action_features.shape[:2], dtype=torch.long),
    )
    flow._prepare_pi_inputs = lambda und_context, gen_tokens=None: (
        und_context,
        gen_tokens,
    )
    flow._encode_prefix = lambda *args, **kwargs: ([], None, False)
    if weight is None:
        flow._read_suffix = lambda **kwargs: (
            torch.zeros_like(kwargs["gen_tokens"])
            if inference
            else kwargs["gen_tokens"]
        )
    else:
        flow.weight = nn.Parameter(weight)
        flow._read_suffix = lambda **kwargs: kwargs["gen_tokens"] * flow.weight
    flow._project_action_output = lambda hidden: hidden
    flow.train(not inference)
    return flow


def make_pi_condition(batch_size: int, hidden_size: int) -> BatchFeature:
    return BatchFeature(
        {
            "pi_und_context": BatchFeature(
                {
                    "inputs_embeds": torch.zeros(batch_size, 1, hidden_size),
                    "und_pad_mask": torch.ones(batch_size, 1, dtype=torch.bool),
                    "position_ids": torch.zeros(batch_size, 1, dtype=torch.long),
                }
            )
        }
    )


def default_parity_config() -> SimpleNamespace:
    return SimpleNamespace(
        action_horizon=4,
        action_dim=3,
        state_input_mode="und",
        training_noise_std=1.0,
        rtc_training_max_delay_steps=2,
        enable_relative_aux_abs_loss=False,
        enable_knowledge_insulation=False,
        velocity_smooth_weight=0.0,
        loss_yaw_weight=1.0,
        relative_loss_use_timestep_reweight=False,
        relative_loss_small_action_boost=0.0,
    )
