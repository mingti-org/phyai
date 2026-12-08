from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Mapping

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import torch

from enactive.core.checkpoint.loading import validate_checkpoint_loading_info


WAN_HF_REPO_ID = "Wan-AI/Wan2.1-I2V-14B-480P"
WAN22_HF_REPO_ID = "Wan-AI/Wan2.2-TI2V-5B"
logger = logging.getLogger(__name__)


def load_diffusion_prior(model: torch.nn.Module, state_dict: Mapping[str, torch.Tensor]) -> tuple[str, ...]:
    """Import a video prior while retaining initialized component interfaces.

    A changed VAE, text encoder, or image encoder changes only the associated
    input/output projection. Preserve its constructor initialization as a unit
    instead of copying a subset of incompatible weights. Core DiT parameters
    must restore exactly. This import policy does not apply to policy resume.

    Return newly initialized module names so the owner can train and persist
    them alongside LoRA adapters.
    """
    target = model.state_dict()
    interfaces = ("patch_embedding", "head.head", "text_embedding.0", "img_emb")
    extensions = ("state_encoder", "action_encoder", "action_decoder", "img_emb") + tuple(
        name for name, _ in model.named_modules()
        if name.endswith((".cross_attn.k_img", ".cross_attn.v_img", ".cross_attn.norm_k_img"))
    )
    initialized = set()
    mismatched = []
    for key in target.keys() & state_dict.keys():
        if target[key].shape == state_dict[key].shape:
            continue
        interface = next((name for name in interfaces if key.startswith(name + ".")), None)
        if interface is None:
            mismatched.append((key, tuple(state_dict[key].shape), tuple(target[key].shape)))
        else:
            initialized.add(interface)
    for name in extensions:
        keys = {key for key in target if key.startswith(name + ".")}
        if keys and keys.isdisjoint(state_dict):
            initialized.add(name)
    omitted = {key for key in target if any(key.startswith(name + ".") for name in initialized)}
    missing = sorted(target.keys() - state_dict.keys() - omitted)
    unexpected = sorted(state_dict.keys() - target.keys())
    validate_checkpoint_loading_info(
        {"missing_keys": missing, "unexpected_keys": unexpected, "mismatched_keys": mismatched},
        model_name="Generator video prior",
    )
    model.load_state_dict({key: tensor for key, tensor in state_dict.items() if key not in omitted}, strict=False)
    if initialized:
        logger.info("Generator prior leaves these modules initialized for training: %s", ", ".join(sorted(initialized)))
    return tuple(sorted(initialized))


def hf_download(filename: str, repo_id: str = WAN_HF_REPO_ID) -> str:
    """Download a file from the specified HuggingFace repo to HF cache."""
    return hf_hub_download(repo_id=repo_id, filename=filename)


def ensure_file(
    path: str | None,
    hf_filename: str,
    repo_id: str = WAN_HF_REPO_ID,
    *,
    downloader: Callable[[str, str], str] | None = None,
) -> str:
    """Use an explicit local file, or download the declared default when unset."""
    if path:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Configured component weights do not exist: {path}")
        return path
    download_fn = downloader or hf_download
    return download_fn(hf_filename, repo_id)


def load_wan_component_weights(
    generator: torch.nn.Module, *, downloader: Callable[[str, str], str] | None = None,
) -> tuple[str, ...]:
    """Load component priors and return the DiT modules initialized for training."""
    dit_dir = generator.model.diffusion_model_pretrained_path
    dit_repo_id = generator.model.diffusion_model_pretrained_repo
    if dit_dir and not os.path.isdir(dit_dir):
        raise FileNotFoundError(f"Configured DiT weights directory does not exist: {dit_dir}")
    if not dit_dir and not dit_repo_id:
        raise ValueError("DiT initialization requires diffusion_model_pretrained_path or diffusion_model_pretrained_repo")
    if generator.text_encoder.dim != 4096 and not generator.text_encoder.text_encoder_pretrained_path:
        raise ValueError("Non-default text encoders require text_encoder_pretrained_path; use skip_component_loading for random initialization")
    if generator.image_encoder.clip_arch != "vit_h_14" and not generator.image_encoder.image_encoder_pretrained_path:
        raise ValueError("Non-default image encoders require image_encoder_pretrained_path; use skip_component_loading for random initialization")
    text_enc_path = ensure_file(
        generator.text_encoder.text_encoder_pretrained_path,
        "models_t5_umt5-xxl-enc-bf16.pth",
        downloader=downloader,
    )
    generator.text_encoder.load_state_dict(torch.load(text_enc_path, map_location="cpu"))

    img_enc_path = ensure_file(
        generator.image_encoder.image_encoder_pretrained_path,
        "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
        downloader=downloader,
    )
    loading_info = generator.image_encoder.model.load_state_dict(torch.load(img_enc_path, map_location="cpu"), strict=False)
    validate_checkpoint_loading_info(
        {"missing_keys": loading_info.missing_keys, "unexpected_keys": loading_info.unexpected_keys},
        allowed_unexpected_patterns=(r"textual\..*", r"log_scale"),
        model_name="Generator image encoder",
    )

    vae_hf_filename = "Wan2.2_VAE.pth" if getattr(generator.vae, "z_dim", 16) == 48 else "Wan2.1_VAE.pth"
    vae_repo_id = WAN22_HF_REPO_ID if getattr(generator.vae, "z_dim", 16) == 48 else WAN_HF_REPO_ID
    vae_path = ensure_file(
        generator.vae.vae_pretrained_path,
        vae_hf_filename,
        repo_id=vae_repo_id,
        downloader=downloader,
    )
    generator.vae.model.load_state_dict(torch.load(vae_path, map_location="cpu"))

    if not dit_dir:
        download_fn = downloader or hf_download
        index_path = download_fn("diffusion_pytorch_model.safetensors.index.json", dit_repo_id)
        dit_dir = os.path.dirname(index_path)
        with open(index_path, "r") as f:
            index = json.load(f)
        for shard_file in sorted(set(index["weight_map"].values())):
            download_fn(shard_file, dit_repo_id)

    safetensors_path = os.path.join(dit_dir, "diffusion_pytorch_model.safetensors")
    safetensors_index_path = os.path.join(dit_dir, "diffusion_pytorch_model.safetensors.index.json")
    state_dict = {}

    if os.path.exists(safetensors_index_path):
        print(f"Loading sharded safetensors using index: {safetensors_index_path}")
        with open(safetensors_index_path, "r") as f:
            index = json.load(f)
        for shard_file in sorted(set(index["weight_map"].values())):
            shard_path = os.path.join(dit_dir, shard_file)
            print(f"Loading shard: {shard_path}")
            state_dict.update(load_file(shard_path))
    elif os.path.exists(safetensors_path):
        print(f"Loading weights from safetensors: {safetensors_path}")
        state_dict = load_file(safetensors_path)
    else:
        raise ValueError(f"No safetensors file found at {safetensors_path} or {safetensors_index_path}")

    return load_diffusion_prior(generator.model, state_dict)
