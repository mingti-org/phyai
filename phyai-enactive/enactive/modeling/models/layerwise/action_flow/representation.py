"""Representation-token hooks for the existing action-flow component."""

from __future__ import annotations

from dataclasses import replace
import json

import torch

from enactive.modeling.components.representation_tokens import RLTTokenTransformer, normalize_rlt_config


def initialize_representation(model, config, *, actor_config=None):
    model.rlt_module = None
    model.rlt_actor = None
    model._representation_training_enabled = config is not None
    if config is not None:
        resolved = normalize_rlt_config(config, understander_hidden_size=model._und_hidden_size)
        model.config.rlt = resolved
        model.rlt_module = RLTTokenTransformer(**resolved).to(dtype=model._target_dtype)
        model.stream_capabilities = replace(model.stream_capabilities, rlt_features=True)
    if actor_config is not None:
        from enactive.modeling.models.common.rlt_actor import RLTActor

        model.rlt_actor = RLTActor(**actor_config)
        if model.rlt_actor.z_dim != model.rlt_module.z_dim:
            raise ValueError("Actor z_dim must match the representation width")
        model.stream_capabilities = replace(
            model.stream_capabilities,
            supports_action_prefix_conditioning=False,
            supports_action_prefix_guidance=False,
        )


def configure_representation_structure(model, requested):
    if requested is None:
        return
    if isinstance(requested, str):
        requested = json.loads(requested)
    # Kernel selection is mutable; tensor structure remains checkpoint-owned.
    # Omitting the kernel field must retain the checkpoint's explicit choice.
    existing = model.config.rlt if model.rlt_module is not None else None
    if existing is not None and isinstance(requested, dict):
        if set(requested) <= {"sdpa_backend"}:
            requested = {**existing, **requested}
        else:
            requested = {"sdpa_backend": existing.get("sdpa_backend", "auto"), **requested}
    config = normalize_rlt_config(requested, understander_hidden_size=model._und_hidden_size)
    if model.rlt_module is not None:

        def structure(value):
            return {key: item for key, item in value.items() if key != "sdpa_backend"}

        if structure(config) != structure(model.config.rlt):
            raise ValueError("model.rlt differs from the checkpoint-owned representation structure")
        model.rlt_module.configure_sdpa_backend(config["sdpa_backend"])
        model.config.rlt = config
        return
    initialize_representation(model, config)
    model.rlt_module.to(device=next(model.understander.parameters()).device)


def configure_representation_declarations(model, *, rlt: dict | str | None, rlt_head: dict | str | None) -> None:
    """Install the feature module and record the deferred head for training or export."""
    configure_representation_structure(model, rlt)
    if rlt_head is not None:
        model.config.set_rlt_head(json.loads(rlt_head) if isinstance(rlt_head, str) else rlt_head)


def configure_representation_training(model, *, enabled):
    module = getattr(model, "rlt_module", None)
    if enabled and module is None:
        raise ValueError("Representation objective requires model.rlt")
    if getattr(model, "rlt_actor", None) is not None:
        raise ValueError("Stage 1 training requires a feature checkpoint without an RL actor")
    model._representation_training_enabled = bool(enabled)
    if module is not None:
        module.requires_grad_(bool(enabled))


def reconstruction_outputs(model, outputs, hidden, mask):
    if hidden is None:
        raise RuntimeError("Representation reconstruction requires final understander hidden states")
    if getattr(model, "_matched_detach_rlt_hidden", False):
        # Native RLinf Stage-1 computes the RLT objective from a detached
        # prefix; the opt-in matched probe uses this to isolate update routing.
        hidden = hidden.detach()
    loss, result = model.rlt_module(hidden, mask)
    outputs["loss_representation"] = loss
    outputs["loss"] = outputs["loss"] + loss
    if "loss_action_per_sample" in outputs:
        outputs["loss_representation_per_sample"] = result["mse_per_sample"]
        outputs["loss_per_sample"] = (
            outputs.get("loss_per_sample", outputs["loss_action_per_sample"]) + result["mse_per_sample"]
        )
    outputs["metric_representation_norm"] = result["z_rl"].float().norm(dim=-1).mean()


def encode_representation(model, hidden, mask):
    if hidden is None:
        raise RuntimeError("Representation extraction requires final understander hidden states")
    return model.rlt_module.encode_flat(hidden, mask).float()


@torch.no_grad()
def extract_rl_observation_batch(model, *, instructions, rgb_views, proprio_state):
    """Run one stateless feature-policy batch, returning normalized proprioception.

    Image/token preparation and action decoding retain their model-owned paths;
    the VLA and representation modules execute once for the entire batch.
    """
    if model.rlt_module is None or model.rlt_actor is not None:
        raise ValueError("Batched RL features require a feature checkpoint without an actor")
    from enactive.modeling.models.layerwise.action_flow.runtime import infer_stateless_policy_batch

    result = infer_stateless_policy_batch(
        model, instructions=instructions, rgb_views=rgb_views, proprio_state=proprio_state
    )
    output = result["output"]
    if output["z_rl"].shape[0] != len(instructions):
        raise ValueError("Feature policy output batch size differs")
    return {
        "z_rl": output["z_rl"].float(),
        "proprio": result["proprio"],
        "ref_chunk": result["actions"],
    }


@torch.no_grad()
def extract_rl_observation(
    model,
    *,
    instruction,
    rgb_views,
    proprio_state,
    policy_state=None,
    visual_memory_frames=None,
    visual_memory_states=None,
    visual_memory_frame_gaps=None,
):
    """Return RL features and, for recurrent policies, the explicit next state."""
    if model.rlt_module is None:
        raise ValueError("This checkpoint has no representation token extractor")
    if model.rlt_actor is not None:
        raise ValueError("RL rollout requires a frozen feature checkpoint without an attached actor")
    device = next(model.parameters()).device
    inputs = model.build_policy_inputs(
        instruction=instruction,
        rgb_views=rgb_views,
        proprio_state=proprio_state,
        device=device,
        visual_memory_frames=visual_memory_frames,
        visual_memory_states=visual_memory_states,
        visual_memory_frame_gaps=visual_memory_frame_gaps,
    )
    if policy_state is not None:
        inputs["policy_state"] = policy_state
    output = model.infer_policy(inputs)
    reference = model.decode_policy_actions(output, proprio_state=proprio_state)
    observation = {
        "z_rl": output["z_rl"].float(),
        "proprio": torch.as_tensor(proprio_state, device=device, dtype=torch.float32)[None],
        "ref_chunk": torch.as_tensor(reference, device=device, dtype=torch.float32)[None],
    }
    if "policy_state" in output:
        observation["policy_state"] = output["policy_state"]
    return observation
