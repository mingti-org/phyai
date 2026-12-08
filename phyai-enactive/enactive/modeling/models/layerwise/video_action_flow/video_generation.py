#!/usr/bin/env python3
"""Packaged video generation runtime for Enactive's LayerwiseModel.

Generates a short video by denoising Wan VAE latents conditioned on a text
prompt, using the layerwise understander/generator split. Optionally compares the result
against the reference Cosmos3OmniPipeline to verify numerical parity.

Pipeline (mirrors the reference cosmos3_diffusers_t2v_demo.py):
  • text prompt → Qwen2 tokenizer → input_ids
  • UniPCMultistepScheduler (flow_shift=10, 35 steps)
  • CFG at guidance_scale=6.0 (2 MoT generator passes per step)
  • Wan VAE decode → pixel frames → mp4

Usage
-----
Step 1: convert weights (only needed once):

    python -m enactive.modeling.models.layerwise.video_action_flow.init_export \\
        --reference-path /path/to/Cosmos3-Nano \\
        --output-dir /tmp/cosmos3_enactive

Step 2: run demo (enactive only):

    python -m enactive.modeling.models.layerwise.video_action_flow.video_generation \\
        --ckpt_dir /tmp/cosmos3_enactive \\
        --prompt_path scripts/configs/prompts/video_generation.py \\
        --prompt "A mobile robot navigates a warehouse aisle and stops at a shelf." \\
        --output outputs/enactive_demo.mp4

Step 3 (optional): compare with reference pipeline:

    python -m enactive.modeling.models.layerwise.video_action_flow.video_generation \\
        --ckpt_dir /tmp/cosmos3_enactive \\
        --prompt "A mobile robot navigates a warehouse aisle and stops at a shelf." \\
        --output outputs/enactive_demo.mp4 \\
        --compare \\
        --ref_output outputs/ref_demo.mp4 \\
        --ref_dir /path/to/Cosmos3-Nano
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from enactive.core.common.video_codec import transcode_mp4_to_h264
from enactive.core.common.dtype import resolve_torch_dtype as _resolve_dtype

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_DEFAULT_PROMPT_PATH = "scripts/configs/prompts/video_generation.py"
_DEFAULT_REF_DIR = ""

# Video resolution kept small for a fast demo run.  For full-resolution parity
# with the reference (720×1280, 189 frames) increase these values.
_DEFAULT_HEIGHT = 480
_DEFAULT_WIDTH = 720
_DEFAULT_NUM_FRAMES = 49   # (49-1)/4 + 1 = 13 latent T-frames
_DEFAULT_STEPS = 35
_DEFAULT_GUIDANCE = 6.0
_DEFAULT_FLOW_SHIFT = 10.0
_DEFAULT_FPS = 24
_DEFAULT_SEED = 1234


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _encode_prompt(
    tokenizer,
    prompt: str,
    device: torch.device,
    prompt_adapter=None,
    max_length: int = 2048,
) -> torch.Tensor:
    """Tokenize a prompt using the Qwen2 chat template (matches reference pipeline).

    The reference Cosmos3OmniPipeline wraps every prompt in the Qwen2 chat
    template (system + user roles) with add_generation_prompt=True, then
    appends [eos_token_id, <|vision_start|>] to signal the start of vision
    generation.  Using raw tokenization without this template gives the model
    a token sequence it was never trained on, producing garbled output.
    """
    if prompt_adapter is None:
        from enactive.core.prompt.config import load_prompt_adapter

        prompt_adapter = load_prompt_adapter(_DEFAULT_PROMPT_PATH)
    rendered = prompt_adapter.render_sample(
        processor=tokenizer,
        instruction=prompt,
        frames=[],
        inference=True,
    )
    if rendered.images or rendered.videos:
        raise ValueError("Video-generation prompt must be text-only")
    ids = tokenizer.encode(rendered.prompt_text, add_special_tokens=False)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    # Append EOS + <|vision_start|> (reference _add_special_tokens)
    ids = list(ids) + [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|vision_start|>"),
    ]
    if len(ids) > max_length:
        ids = ids[:max_length]
    return torch.tensor(ids, dtype=torch.long, device=device)


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------

def _make_unipc_flow_scheduler(num_inference_steps: int, device: torch.device):
    """UniPC scheduler with the reference Cosmos3 Karras→flow sigma mapping.

    Mirrors cosmos3_diffusers_t2v_demo.py: Karras sigmas (sigma_max=200,
    sigma_min=0.147, rho=7) mapped into flow space.  diffusers 0.35.2 cannot
    combine use_karras_sigmas + use_flow_sigmas, so the mapping is patched in
    manually.  Used for both the vision and (joint) action streams so the two
    modalities share one denoising schedule (independent_action_schedule=false).
    """
    import numpy as np
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    scheduler = UniPCMultistepScheduler(
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
        num_train_timesteps=1000,
        flow_shift=1.0,
        solver_order=2,
        solver_type="bh2",
        lower_order_final=True,
        timestep_spacing="linspace",
    )
    scheduler.set_timesteps(num_inference_steps, device=device)
    _rho = 7.0
    _s_max, _s_min = 200.0, 0.147
    _t = np.linspace(0, 1, num_inference_steps)
    _karras = (_s_max ** (1 / _rho) + _t * (_s_min ** (1 / _rho) - _s_max ** (1 / _rho))) ** _rho
    _flow = _karras / (_karras + 1)           # → [0.128, 0.995]
    _ts = (_flow * 1000).round().astype(int)  # timesteps in [128, 995]
    _flow_with_zero = np.append(_flow, 0.0).astype(np.float32)
    scheduler.sigmas = torch.tensor(_flow_with_zero, device=device)
    scheduler.timesteps = torch.tensor(_ts, device=device, dtype=torch.long)
    return scheduler


def _offload_mot_before_vae(model, device: torch.device, *, enabled: bool) -> None:
    if not enabled:
        return
    model.understander.to("cpu")
    model.generator.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("[enactive] offloaded understander/generator to CPU before VAE decode")


# ---------------------------------------------------------------------------
# Layerwise video-action-flow video generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_video_enactive(
    model,
    tokenizer,
    vae,
    prompt: str,
    negative_prompt: str = "",
    num_frames: int = _DEFAULT_NUM_FRAMES,
    height: int = _DEFAULT_HEIGHT,
    width: int = _DEFAULT_WIDTH,
    num_inference_steps: int = _DEFAULT_STEPS,
    guidance_scale: float = _DEFAULT_GUIDANCE,
    flow_shift: float = _DEFAULT_FLOW_SHIFT,
    fps: float = _DEFAULT_FPS,
    seed: int = _DEFAULT_SEED,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.bfloat16,
    prompt_adapter=None,
    offload_model_before_vae: bool = False,
) -> torch.Tensor:
    """Denoise video latents conditioned on *prompt* and return pixel frames.

    Returns
    -------
    torch.Tensor  shape [num_frames, H, W, 3], values in [0, 1], on CPU.
    """
    from enactive.modeling.models.layerwise.video_action_flow.sequence_packer import pack_single_sample

    if model.generator.generator_memory is not None:
        raise ValueError("Video demo requires a stateless checkpoint; use the policy get_action API with policy_state for generator memory")
    if device is None:
        device = next(model.understander.parameters()).device

    # ------------------------------------------------------------------ #
    # Tokenise prompts
    # ------------------------------------------------------------------ #
    pos_ids = _encode_prompt(tokenizer, prompt, device, prompt_adapter)  # [L_pos]
    neg_ids = _encode_prompt(tokenizer, negative_prompt, device, prompt_adapter)  # [L_neg]
    do_cfg = guidance_scale > 1.0

    # ------------------------------------------------------------------ #
    # Latent dimensions
    # Wan VAE: temporal_factor=4, spatial_factor=16, latent_channels=48
    # ------------------------------------------------------------------ #
    latent_t = (num_frames - 1) // 4 + 1
    latent_h = height // 16
    latent_w = width // 16
    latent_c = 48

    # ------------------------------------------------------------------ #
    # Scheduler (matches reference cosmos3_diffusers_t2v_demo.py)
    # ------------------------------------------------------------------ #
    scheduler = _make_unipc_flow_scheduler(num_inference_steps, device)

    # ------------------------------------------------------------------ #
    # Initial noisy latents (scaled to scheduler's first sigma)
    # ------------------------------------------------------------------ #
    generator = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn(
        1, latent_c, latent_t, latent_h, latent_w,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    latents = latents * scheduler.init_noise_sigma

    vae_scale_factor_temporal = model.config.vae_scale_factor_temporal

    print(
        f"[enactive] generating {num_frames} frames at {height}×{width} "
        f"(latent {latent_t}×{latent_h}×{latent_w}), "
        f"{num_inference_steps} steps, cfg={guidance_scale}"
    )

    # ------------------------------------------------------------------ #
    # Pre-compute packed sequence structure (shapes/positions are static).
    # Only vision_tokens needs updating each step with the current latents.
    # action_tokens=None: pure video generation, no action in gen stream
    # (matches the reference Cosmos3OmniPipeline for T2V generation).
    # ------------------------------------------------------------------ #
    _pack_kwargs = dict(
        action_tokens=None,
        transformer_config=model.understander.config,
        condition_vision_frame_indexes=[],
        condition_action_frame_indexes=[],
        vae_scale_factor_temporal=vae_scale_factor_temporal,
        fps=float(fps),
        device=device,
    )
    packed_pos = pack_single_sample(
        input_ids=pos_ids, vision_latents=latents, **_pack_kwargs
    )
    packed_neg = (
        pack_single_sample(
            input_ids=neg_ids, vision_latents=latents, **_pack_kwargs
        )
        if do_cfg else None
    )
    n_noisy_v: int = packed_pos["num_noisy_vision_tokens"]

    def _fwd(packed: dict, vis_ts: torch.Tensor, und_kv_cache=None, return_und_kv_cache=False):
        """Single MoT generator forward → (preds_vision[0], und_kv_cache | None).

        On the first denoising step pass return_und_kv_cache=True to get the
        per-layer (k_und, v_und) cache.  On subsequent steps pass
        und_kv_cache=<cache> to skip the und (understander) stream entirely —
        cutting compute by ~50% per step because und is independent of the
        noisy gen latents.
        """
        result = model.generator.forward_tokens(
            understander=model.understander,
            input_ids=packed["input_ids"],
            text_indexes=packed["text_indexes"],
            position_ids=packed["position_ids"],
            und_len=packed["und_len"],
            sequence_length=packed["sequence_length"],
            vision_tokens=packed["vision_tokens"],
            vision_token_shapes=packed["vision_token_shapes"],
            vision_sequence_indexes=packed["vision_sequence_indexes"],
            vision_mse_loss_indexes=packed["vision_mse_loss_indexes"],
            vision_timesteps=vis_ts,
            vision_noisy_frame_indexes=packed["vision_noisy_frame_indexes"],
            action_tokens=None,
            action_token_shapes=None,
            action_sequence_indexes=None,
            action_mse_loss_indexes=None,
            action_timesteps=None,
            action_noisy_frame_indexes=None,
            action_domain_ids=None,
            und_kv_cache=und_kv_cache,
            return_und_kv_cache=return_und_kv_cache,
        )
        preds_vision = result[0]
        cache_out = result[3] if return_und_kv_cache else None
        return preds_vision[0], cache_out   # [1, C, T, H, W], cache

    # ------------------------------------------------------------------ #
    # Denoising loop
    # und K/V cache: computed on step 0, reused for steps 1-34.
    # ------------------------------------------------------------------ #
    und_cache_pos = None   # per-layer (k_und, v_und) for positive condition
    und_cache_neg = None   # per-layer (k_und, v_und) for negative condition

    for step_i, t in enumerate(scheduler.timesteps):
        t_val = float(t.item())

        # Update vision latents in-place (only per-step mutable field).
        packed_pos["vision_tokens"] = [latents]
        if packed_neg is not None:
            packed_neg["vision_tokens"] = [latents]

        vis_ts = torch.full((n_noisy_v,), t_val, device=device, dtype=torch.float32)

        # Collect und K/V cache on the first step; reuse thereafter.
        collect = step_i == 0
        v_pos, new_cache = _fwd(packed_pos, vis_ts, und_kv_cache=und_cache_pos, return_und_kv_cache=collect)
        if collect:
            und_cache_pos = new_cache

        if do_cfg and packed_neg is not None:
            v_neg, new_cache_neg = _fwd(packed_neg, vis_ts, und_kv_cache=und_cache_neg, return_und_kv_cache=collect)
            if collect:
                und_cache_neg = new_cache_neg
            # CFG: steer velocity toward conditioning
            v_pred = v_neg + guidance_scale * (v_pos - v_neg)
        else:
            v_pred = v_pos

        # Scheduler step: update latents using predicted velocity.
        # UniPC step() accepts arbitrary-shaped tensors; it operates elementwise.
        latents = scheduler.step(v_pred, t, latents).prev_sample

        if (step_i + 1) % 5 == 0 or step_i == 0:
            print(f"  step {step_i + 1}/{num_inference_steps}  t={t_val:.0f}  "
                  f"latent_std={latents.std().item():.4f}")

    # ------------------------------------------------------------------ #
    # VAE decode: normalized latents → pixel frames
    # ------------------------------------------------------------------ #
    # Denormalize: latents in enactive convention are (raw - mean) * inv_std
    # so raw = latents / inv_std + mean = latents * std + mean
    vae_mean = model._vae_latents_mean
    vae_inv_std = model._vae_latents_inv_std
    if vae_mean is None:
        raw_latents = latents
    else:
        vae_std = 1.0 / vae_inv_std.to(device=device, dtype=dtype)
        vae_mean_ = vae_mean.to(device=device, dtype=dtype)
        # Shape: [1, C, 1, 1, 1] for broadcasting
        vae_std = vae_std.view(1, -1, 1, 1, 1)
        vae_mean_ = vae_mean_.view(1, -1, 1, 1, 1)
        raw_latents = latents * vae_std + vae_mean_

    _offload_mot_before_vae(model, device, enabled=offload_model_before_vae)
    vae.to(device=device, dtype=dtype)
    with torch.no_grad():
        video = vae.decode(raw_latents).sample   # [1, C, T, H, W], fp32

    # Normalise to [0, 1] and convert to [T, H, W, C] uint8-compatible float.
    video = (video.clamp(-1, 1) + 1.0) / 2.0   # [0, 1]
    # [1, C, T, H, W] → [T, H, W, C]
    video = video[0].permute(1, 2, 3, 0).float().cpu()
    return video


# ---------------------------------------------------------------------------
# Layerwise video-action-flow JOINT video + action generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_video_and_action_enactive(
    model,
    tokenizer,
    vae,
    prompt: str,
    negative_prompt: str = "",
    num_frames: int = _DEFAULT_NUM_FRAMES,
    height: int = _DEFAULT_HEIGHT,
    width: int = _DEFAULT_WIDTH,
    num_inference_steps: int = _DEFAULT_STEPS,
    guidance_scale: float = _DEFAULT_GUIDANCE,
    fps: float = _DEFAULT_FPS,
    seed: int = _DEFAULT_SEED,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.bfloat16,
    prompt_adapter=None,
    offload_model_before_vae: bool = False,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Jointly denoise video latents AND action tokens in a SINGLE MoT pass.

    This verifies that the *one* base Cosmos3-Nano checkpoint emits both a future
    video and an action trajectory together: the vision VAE latents and the
    action tokens are packed into one gen-stream sequence and denoised with a
    shared timestep schedule — exactly the joint scheme used at training time in
    ``compute_mot_training_losses`` (independent_action_schedule=false).

    Video uses classifier-free guidance (as in the pure-video demo); the action
    stream is denoised from the conditional pass only, matching the no-CFG policy
    sampler in ``generate_mot_policy_action``.

    Returns
    -------
    (video_frames, action_pred)
        video_frames : [num_frames, H, W, 3] float in [0, 1] on CPU.
        action_pred  : [action_horizon, raw_action_dim] float on CPU — the
                       denoised action trajectory (meaningful leading dims only).
    """
    from enactive.modeling.models.layerwise.video_action_flow.sequence_packer import pack_single_sample
    from enactive.modeling.models.layerwise.video_action_flow.runtime import generator_state_for_batch
    if model.generator.generator_memory is not None:
        raise ValueError("Video demo requires a stateless checkpoint; use the policy get_action API with policy_state for generator memory")

    if device is None:
        device = next(model.understander.parameters()).device

    state = generator_state_for_batch(model, {"state": state}, batch_size=1)

    pos_ids = _encode_prompt(tokenizer, prompt, device, prompt_adapter)
    neg_ids = _encode_prompt(tokenizer, negative_prompt, device, prompt_adapter)
    do_cfg = guidance_scale > 1.0

    # Vision latent dims (Wan VAE: temporal/4, spatial/16, 48 channels).
    latent_t = (num_frames - 1) // 4 + 1
    latent_h = height // 16
    latent_w = width // 16
    latent_c = 48

    # Action dims come from the checkpoint (camera_pose: horizon 1, dim 64, raw 9).
    action_horizon = int(model.action_horizon)
    action_dim = int(model.action_dim)
    raw_action_dim = int(model.raw_action_dim)

    # Separate scheduler instances (UniPC keeps per-tensor multistep history) but
    # built identically, so vision and action share one timestep schedule.
    scheduler_v = _make_unipc_flow_scheduler(num_inference_steps, device)
    scheduler_a = _make_unipc_flow_scheduler(num_inference_steps, device)

    generator = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn(
        1, latent_c, latent_t, latent_h, latent_w,
        generator=generator, device=device, dtype=dtype,
    ) * scheduler_v.init_noise_sigma
    action_latents = torch.randn(
        action_horizon, action_dim, generator=generator, device=device, dtype=dtype,
    ) * scheduler_a.init_noise_sigma
    if raw_action_dim < action_dim:
        action_latents[:, raw_action_dim:] = 0.0

    vae_scale_factor_temporal = model.config.vae_scale_factor_temporal

    print(
        f"[enactive] JOINT video+action: {num_frames} frames at {height}×{width} "
        f"(latent {latent_t}×{latent_h}×{latent_w}); "
        f"action horizon={action_horizon} dim={action_dim} (raw={raw_action_dim}, "
        f"domain={model.domain_name}); {num_inference_steps} steps, cfg={guidance_scale}"
    )

    _pack_kwargs = dict(
        transformer_config=model.generator.config,
        state_tokens=state,
        condition_vision_frame_indexes=[],   # all video frames noisy (pure generation)
        condition_action_frame_indexes=[],   # all action steps noisy
        vae_scale_factor_temporal=vae_scale_factor_temporal,
        fps=float(fps),
        device=device,
    )
    packed_pos = pack_single_sample(
        input_ids=pos_ids, vision_latents=latents, action_tokens=action_latents, **_pack_kwargs
    )
    packed_neg = (
        pack_single_sample(
            input_ids=neg_ids, vision_latents=latents, action_tokens=action_latents, **_pack_kwargs
        )
        if do_cfg else None
    )
    n_noisy_v: int = packed_pos["num_noisy_vision_tokens"]
    n_noisy_a: int = packed_pos["num_noisy_action_tokens"]
    domain_ids = [torch.tensor(model.domain_id, device=device)]

    def _fwd(packed, vis_ts, act_ts, und_kv_cache=None, return_und_kv_cache=False):
        """Single joint MoT pass → (preds_vision[0], preds_action[0], und_kv_cache | None)."""
        result = model.generator.forward_tokens(
            understander=model.understander,
            input_ids=packed["input_ids"],
            text_indexes=packed["text_indexes"],
            position_ids=packed["position_ids"],
            und_len=packed["und_len"],
            sequence_length=packed["sequence_length"],
            state_tokens=packed["state_tokens"],
            state_sequence_indexes=packed["state_sequence_indexes"],
            gen_attn_mask=packed["gen_attn_mask"],
            vision_tokens=packed["vision_tokens"],
            vision_token_shapes=packed["vision_token_shapes"],
            vision_sequence_indexes=packed["vision_sequence_indexes"],
            vision_mse_loss_indexes=packed["vision_mse_loss_indexes"],
            vision_timesteps=vis_ts,
            vision_noisy_frame_indexes=packed["vision_noisy_frame_indexes"],
            action_tokens=packed["action_tokens"],
            action_token_shapes=packed["action_token_shapes"],
            action_sequence_indexes=packed["action_sequence_indexes"],
            action_mse_loss_indexes=packed["action_mse_loss_indexes"],
            action_timesteps=act_ts,
            action_noisy_frame_indexes=packed["action_noisy_frame_indexes"],
            action_domain_ids=domain_ids,
            und_kv_cache=und_kv_cache,
            return_und_kv_cache=return_und_kv_cache,
        )
        preds_vision = result[0]
        preds_action = result[2]
        if preds_action is None:
            raise RuntimeError(
                "generator returned preds_action=None — this checkpoint has no action "
                "generation pathway (action_gen=false)."
            )
        cache_out = result[3] if return_und_kv_cache else None
        return preds_vision[0], preds_action[0], cache_out

    und_cache_pos = None
    und_cache_neg = None

    for step_i, t in enumerate(scheduler_v.timesteps):
        t_val = float(t.item())
        packed_pos["vision_tokens"] = [latents]
        packed_pos["action_tokens"] = [action_latents]
        if packed_neg is not None:
            packed_neg["vision_tokens"] = [latents]
            packed_neg["action_tokens"] = [action_latents]

        vis_ts = torch.full((n_noisy_v,), t_val, device=device, dtype=torch.float32)
        act_ts = (
            torch.full((n_noisy_a,), t_val, device=device, dtype=torch.float32)
            if n_noisy_a > 0 else None
        )

        collect = step_i == 0
        v_pos, a_pos, new_cache = _fwd(packed_pos, vis_ts, act_ts, und_kv_cache=und_cache_pos, return_und_kv_cache=collect)
        if collect:
            und_cache_pos = new_cache

        if do_cfg and packed_neg is not None:
            v_neg, _a_neg, new_cache_neg = _fwd(packed_neg, vis_ts, act_ts, und_kv_cache=und_cache_neg, return_und_kv_cache=collect)
            if collect:
                und_cache_neg = new_cache_neg
            v_pred = v_neg + guidance_scale * (v_pos - v_neg)
        else:
            v_pred = v_pos
        a_pred = a_pos   # action denoised conditionally (no CFG), like the policy sampler

        latents = scheduler_v.step(v_pred, t, latents).prev_sample
        if n_noisy_a > 0:
            a_vel = a_pred.clone()
            if raw_action_dim < action_dim:
                a_vel[:, raw_action_dim:] = 0.0
            action_latents = scheduler_a.step(
                a_vel.unsqueeze(0), t, action_latents.unsqueeze(0)
            ).prev_sample.squeeze(0)
            if raw_action_dim < action_dim:
                action_latents[:, raw_action_dim:] = 0.0

        if (step_i + 1) % 5 == 0 or step_i == 0:
            print(
                f"  step {step_i + 1}/{num_inference_steps}  t={t_val:.0f}  "
                f"latent_std={latents.std().item():.4f}  "
                f"action_std={action_latents[:, :raw_action_dim].std().item():.4f}"
            )

    # VAE decode (same denormalization as the pure-video path).
    vae_mean = model._vae_latents_mean
    vae_inv_std = model._vae_latents_inv_std
    if vae_mean is None:
        raw_latents = latents
    else:
        vae_std = (1.0 / vae_inv_std.to(device=device, dtype=dtype)).view(1, -1, 1, 1, 1)
        vae_mean_ = vae_mean.to(device=device, dtype=dtype).view(1, -1, 1, 1, 1)
        raw_latents = latents * vae_std + vae_mean_

    _offload_mot_before_vae(model, device, enabled=offload_model_before_vae)
    vae.to(device=device, dtype=dtype)
    with torch.no_grad():
        video = vae.decode(raw_latents).sample
    video = (video.clamp(-1, 1) + 1.0) / 2.0
    video = video[0].permute(1, 2, 3, 0).float().cpu()

    action_pred = action_latents[:, :raw_action_dim].float().cpu()
    return video, action_pred


# ---------------------------------------------------------------------------
# Reference pipeline (optional comparison)
# ---------------------------------------------------------------------------

def generate_video_reference(
    ref_dir: str,
    prompt: str,
    negative_prompt: str = "",
    num_frames: int = _DEFAULT_NUM_FRAMES,
    height: int = _DEFAULT_HEIGHT,
    width: int = _DEFAULT_WIDTH,
    num_inference_steps: int = _DEFAULT_STEPS,
    guidance_scale: float = _DEFAULT_GUIDANCE,
    flow_shift: float = _DEFAULT_FLOW_SHIFT,
    fps: int = _DEFAULT_FPS,
    seed: int = _DEFAULT_SEED,
) -> torch.Tensor:
    """Run the reference Cosmos3OmniPipeline and return pixel frames [T,H,W,C]."""
    import sys
    ref_packages = Path(ref_dir).parent.parent.parent / "packages"
    if ref_packages.is_dir():
        sys.path.insert(0, str(ref_packages))
    # Alternatively, use installed diffusers from the venv which already has Cosmos3
    from diffusers import Cosmos3OmniPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    pipe = Cosmos3OmniPipeline.from_pretrained(
        ref_dir,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        device_map="cuda",
        enable_safety_checker=False,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config,
        flow_shift=flow_shift,
    )

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=None,
        num_frames=num_frames,
        height=height,
        width=width,
        fps=fps,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        enable_sound=False,
        add_resolution_template=False,
        add_duration_template=False,
        enable_safety_check=False,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    )
    # result.video: list[PIL.Image] or [T, H, W, C] tensor
    video = result.video
    if isinstance(video, torch.Tensor):
        frames = video[0]  # [T, H, W, C]
    else:
        import numpy as np
        frames = torch.from_numpy(
            np.stack([np.array(f, dtype=np.float32) / 255.0 for f in video], axis=0)
        )
    return frames


# ---------------------------------------------------------------------------
# Video export helper
# ---------------------------------------------------------------------------

def save_video(frames: torch.Tensor, path: Path, fps: int = 24) -> None:
    """Save [T, H, W, C] float tensor (values in [0,1]) as an mp4 file."""
    try:
        import torchvision.io as tvio  # type: ignore[import]
        # torchvision expects uint8 [T, H, W, C]
        frames_u8 = (frames.clamp(0, 1) * 255).byte()
        tvio.write_video(str(path), frames_u8, fps=fps)
        transcode_mp4_to_h264(path)
        print(f"[+] saved {path}  ({frames.shape[0]} frames, {fps} fps)")
        return
    except ImportError:
        pass

    try:
        import imageio  # type: ignore[import]
        frames_u8 = (frames.clamp(0, 1).numpy() * 255).astype("uint8")
        imageio.mimwrite(str(path), list(frames_u8), fps=fps, format="mp4", macro_block_size=1)
        transcode_mp4_to_h264(path)
        print(f"[+] saved {path}  ({frames.shape[0]} frames, {fps} fps)")
        return
    except ImportError:
        pass

    # Fallback: save individual PNG frames.
    frames_dir = path.with_suffix("")
    frames_dir.mkdir(exist_ok=True)
    try:
        from PIL import Image
        for i, frame in enumerate(frames):
            img = Image.fromarray((frame.clamp(0, 1).numpy() * 255).astype("uint8"))
            img.save(frames_dir / f"frame_{i:04d}.png")
        print(f"[+] saved frames to {frames_dir}/  ({len(frames)} pngs)")
    except ImportError:
        print(
            "[!] Neither torchvision, imageio, nor PIL found.  "
            f"Saving raw tensor to {path.with_suffix('.pt')}"
        )
        torch.save(frames, path.with_suffix(".pt"))


# ---------------------------------------------------------------------------
# Comparison metrics
# ---------------------------------------------------------------------------

def compare_videos(enactive_frames: torch.Tensor, ref_frames: torch.Tensor) -> None:
    """Print PSNR and mean-absolute-error between two video tensors [T,H,W,C]."""
    if enactive_frames.shape != ref_frames.shape:
        print(
            f"[!] Shape mismatch: enactive={tuple(enactive_frames.shape)} "
            f"ref={tuple(ref_frames.shape)} — skipping comparison"
        )
        return
    mae = (enactive_frames - ref_frames).abs().mean().item()
    mse = F.mse_loss(enactive_frames.float(), ref_frames.float()).item()
    psnr = 10 * math.log10(1.0 / (mse + 1e-10))
    print(f"[comparison]  MAE={mae:.5f}  MSE={mse:.5f}  PSNR={psnr:.2f} dB")
    if psnr > 40:
        print("  ✓ PSNR > 40 dB — outputs are numerically very close.")
    elif psnr > 30:
        print("  ~ PSNR 30-40 dB — minor numerical differences (dtype, scheduler precision).")
    else:
        print("  ✗ PSNR < 30 dB — significant divergence; check weight loading.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Video generation demo with Enactive LayerwiseModel.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--ckpt_dir",
        required=True,
        help="Path to a self-contained Layerwise video-action-flow checkpoint.",
    )
    parser.add_argument("--output", default="outputs/cosmos3_demo/enactive_demo.mp4")
    parser.add_argument("--prompt_path", default=_DEFAULT_PROMPT_PATH)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative_prompt", default="")
    parser.add_argument("--num_frames", type=int, default=_DEFAULT_NUM_FRAMES)
    parser.add_argument("--height", type=int, default=_DEFAULT_HEIGHT)
    parser.add_argument("--width", type=int, default=_DEFAULT_WIDTH)
    parser.add_argument("--steps", type=int, default=_DEFAULT_STEPS)
    parser.add_argument("--guidance_scale", type=float, default=_DEFAULT_GUIDANCE)
    parser.add_argument("--flow_shift", type=float, default=_DEFAULT_FLOW_SHIFT)
    parser.add_argument("--fps", type=int, default=_DEFAULT_FPS)
    parser.add_argument("--seed", type=int, default=_DEFAULT_SEED)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--offload_model_before_vae",
        action="store_true",
        help="Move the MoT understander/generator to CPU before VAE decode to reduce peak GPU memory.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also run the reference Cosmos3OmniPipeline and compare outputs.",
    )
    parser.add_argument(
        "--ref_dir",
        default=_DEFAULT_REF_DIR,
        help="Reference HF snapshot path (used only with --compare).",
    )
    parser.add_argument("--ref_output", default="outputs/cosmos3_demo/ref_demo.mp4")
    parser.add_argument(
        "--with_action",
        action="store_true",
        help="Jointly generate video AND an action trajectory in one MoT pass "
             "(verifies the checkpoint's joint video+action pathway).",
    )
    parser.add_argument(
        "--action_output",
        default="outputs/cosmos3_demo/enactive_action.json",
        help="Where to write the denoised action trajectory (only with --with_action).",
    )
    args = parser.parse_args()
    if args.compare and not args.ref_dir:
        parser.error("--compare requires --ref_dir")

    from enactive.core.prompt.config import load_prompt_adapter

    prompt_adapter = load_prompt_adapter(args.prompt_path)
    prompt = args.prompt
    negative_prompt = args.negative_prompt

    dtype = _resolve_dtype(args.dtype)
    device = torch.device(args.device)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Load Enactive LayerwiseModel
    # ------------------------------------------------------------------ #
    print(f"[enactive] loading model from {args.ckpt_dir} …")
    from enactive.modeling.models.layerwise.model import LayerwiseModel

    model = LayerwiseModel.from_pretrained(args.ckpt_dir)
    model.to(device=device, dtype=dtype)
    # Cosmos3 keeps time_embedder in fp32 in the reference implementation.
    # Our custom from_pretrained bypasses diffusers' ModelMixin.to() guard,
    # so we restore fp32 manually here.
    model.generator.time_embedder.to(torch.float32)
    model.eval()

    if model.vae is None:
        raise RuntimeError(
            "VAE not loaded. Ensure vae_pretrained_path in config.json is correct."
        )
    if model.tokenizer is None:
        raise RuntimeError(
            "Tokenizer not loaded. Ensure text_tokenizer_path in config.json points to "
            "a local directory (the reference HF text_tokenizer/ subdirectory)."
        )

    # ------------------------------------------------------------------ #
    # Generate with Enactive
    # ------------------------------------------------------------------ #
    if args.with_action:
        enactive_frames, action_pred = generate_video_and_action_enactive(
            model=model,
            tokenizer=model.tokenizer,
            vae=model.vae,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            fps=float(args.fps),
            seed=args.seed,
            device=device,
            dtype=dtype,
            prompt_adapter=prompt_adapter,
            offload_model_before_vae=args.offload_model_before_vae,
        )
        save_video(enactive_frames, out_path, fps=args.fps)

        # ----- Verify + persist the jointly-generated action trajectory ----- #
        finite = bool(torch.isfinite(action_pred).all().item())
        action_list = action_pred.tolist()
        action_path = Path(args.action_output)
        action_path.parent.mkdir(parents=True, exist_ok=True)
        import json as _json
        with action_path.open("w", encoding="utf-8") as f:
            _json.dump(
                {
                    "prompt": prompt,
                    "prompt_path": args.prompt_path,
                    "domain_name": model.domain_name,
                    "action_horizon": int(model.action_horizon),
                    "raw_action_dim": int(model.raw_action_dim),
                    "action_dim": int(model.action_dim),
                    "action": action_list,
                },
                f,
                indent=2,
            )
        print("\n[verify] JOINT video+action generation")
        print(f"  video frames : {tuple(enactive_frames.shape)} → {out_path}")
        print(f"  action shape : {tuple(action_pred.shape)} (horizon × raw_action_dim)")
        print(f"  action finite: {finite}")
        print(f"  action[0]    : {[round(x, 4) for x in action_list[0]]}")
        print(f"  saved action → {action_path}")
        if not finite:
            raise RuntimeError("Joint action output contains NaN/Inf — generation diverged.")
        print("  ✓ single checkpoint produced BOTH video and a finite action trajectory.")
    else:
        enactive_frames = generate_video_enactive(
            model=model,
            tokenizer=model.tokenizer,
            vae=model.vae,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            flow_shift=args.flow_shift,
            fps=float(args.fps),
            seed=args.seed,
            device=device,
            dtype=dtype,
            prompt_adapter=prompt_adapter,
            offload_model_before_vae=args.offload_model_before_vae,
        )
        save_video(enactive_frames, out_path, fps=args.fps)

    # ------------------------------------------------------------------ #
    # (Optional) Run reference pipeline and compare
    # ------------------------------------------------------------------ #
    if args.compare:
        print("\n[ref] running reference Cosmos3OmniPipeline …")
        ref_path = Path(args.ref_output)
        ref_path.parent.mkdir(parents=True, exist_ok=True)

        ref_frames = generate_video_reference(
            ref_dir=args.ref_dir,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            flow_shift=args.flow_shift,
            fps=args.fps,
            seed=args.seed,
        )
        save_video(ref_frames, ref_path, fps=args.fps)
        compare_videos(enactive_frames, ref_frames)


if __name__ == "__main__":
    main()
