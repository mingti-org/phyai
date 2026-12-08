"""Build a self-contained Generator initialization checkpoint from the
Generator model config, pouring in the relevant Wan video priors.

The Model YAML owns the component structure. Export arguments supply component priors.

``model_type=generator`` identifies the architecture. The generator variant (Wan2.1-14B,
Wan2.2-TI2V-5B, ...) is expressed entirely by the model config; no flags, no new
model class. The source of truth is the ``generator_init_config`` mapping inside
``scripts/configs/models/enactive_generator__*.yaml``.

Usage:
    GENERATOR_MODELS=/path/to/models uv run python -u \
        -m enactive.modeling.models.generator.init_export \
        --model-config scripts/configs/models/enactive_generator__wan2_2_ti2v_5b_umt5_xxl_clip_vit_h_14_droid.yaml \
        --out-dir output/policy-generator-5b-droid \
        --dtype bfloat16

The DiT prior is selected by its explicit initialization source, independently
of VAE latent width. VAE priors follow the VAE component; the text /
image encoders load from the Wan2.1 bundle or from explicit encoder paths. Layers with no matching prior (img_emb, action/state experts, and any
re-dimensioned projection) are randomly initialised — these are the parameters
training is expected to learn.

Pass ``--skip-weights`` to construct the graph without loading any priors
(pure shape build, no downloads / no GPU bundle needed) for quick smoke checks.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import yaml

from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.schema import (
    assert_brand_neutral_checkpoint_payload,
    finalize_policy_checkpoint,
)
from enactive.core.config.composition import validate_model_source_ownership
from enactive.modeling.models.generator.composition import generator_template_structure, normalize_generator_spec
from enactive.modeling.models.generator.checkpoint_validation import validate_checkpoint_weights
from enactive.core.common.dtype import resolve_torch_dtype as _resolve_dtype

logger = logging.getLogger(__name__)
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a self-contained Generator checkpoint from a model config")
    p.add_argument("--model-config", required=True, help="path to scripts/configs/models/enactive_generator__*.yaml")
    p.add_argument(
        "--data-config",
        required=True,
        help="Data YAML that owns the exported checkpoint action_horizon",
    )
    p.add_argument("--out-dir", required=True, help="output Generator checkpoint directory")
    p.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"))
    p.add_argument("--max-shard-size", default="5GB", help="safetensors shard size (HF format)")
    p.add_argument("--tokenizer-path", default=None, help="tokenizer dir (auto-detected from $GENERATOR_MODELS if omitted)")
    p.add_argument("--generator-text-encoder-path", help="local Wan text encoder weights")
    p.add_argument("--generator-image-encoder-path", help="local Wan image encoder weights")
    p.add_argument("--wan22-dir", default=os.environ.get("WAN22_DIR"),
                   help="local Wan2.2-TI2V-5B bundle dir (DiT shards + Wan2.2_VAE.pth); "
                        "defaults to $WAN22_DIR or $GENERATOR_MODELS/Wan2.2-TI2V-5B")
    p.add_argument("--skip-weights", action="store_true",
                   help="build the graph without loading any Wan priors (shape-only smoke build)")
    return p.parse_args()


def _resolve_wan22_dir(arg: str | None) -> str | None:
    for cand in (arg, os.path.join(os.environ.get("GENERATOR_MODELS", ""), "Wan2.2-TI2V-5B")):
        if cand and os.path.isdir(cand):
            return cand
    return None


def _fill_wan22_paths(cfg_kwargs: dict[str, Any], wan22_dir: str | None) -> None:
    """Point the Wan2.2 DiT / VAE38 at the LOCAL bundle.

    The 5B DiT source and VAE38 priors live in the Wan2.2-TI2V-5B
    bundle, NOT in the Wan2.1 bundle that enactive.modeling.models.generator.model._inject_local_pretrained_paths
    fills from. We set those two paths here (only when still null) so _inject
    leaves them untouched and only fills the encoders (UMT5-xxl / ViT-H) from the
    Wan2.1 bundle. The declared DiT source stays independent of the VAE choice.
    """
    if not wan22_dir:
        return
    inner = cfg_kwargs.get("generator_cfg", {}).get("config", {})
    dm = inner.get("diffusion_model_cfg", {})
    if dm.get("diffusion_model_pretrained_repo") == "Wan-AI/Wan2.2-TI2V-5B" and not dm.get("diffusion_model_pretrained_path"):
        dm["diffusion_model_pretrained_path"] = wan22_dir
    vae = inner.get("vae_cfg", {})
    if vae.get("component_type") == "wan_video_vae_38" and not vae.get("vae_pretrained_path"):
        vae_pth = os.path.join(wan22_dir, "Wan2.2_VAE.pth")
        if os.path.exists(vae_pth):
            vae["vae_pretrained_path"] = vae_pth


def _resolve_tokenizer(tokenizer_path: str | None) -> str | None:
    if tokenizer_path:
        if not os.path.isdir(tokenizer_path):
            raise FileNotFoundError(f"Tokenizer directory does not exist: {tokenizer_path}")
        return tokenizer_path
    models_root = os.environ.get("GENERATOR_MODELS", "")
    if models_root:
        candidate = os.path.join(models_root, "Wan2.1-I2V-14B-480P", "google", "umt5-xxl")
        if os.path.isdir(candidate):
            return candidate
    return None


def _component_param_counts(model) -> dict[str, int]:
    head = model.generator
    parts: dict[str, int] = {}
    for name in ("model", "text_encoder", "image_encoder", "vae"):
        mod = getattr(head, name, None)
        if mod is not None:
            parts[name] = sum(p.numel() for p in mod.parameters())
    return parts


def _dtype_name(torch_dtype: torch.dtype | None) -> str | None:
    if torch_dtype is None:
        return None
    if torch_dtype == torch.bfloat16:
        return "bfloat16"
    if torch_dtype == torch.float16:
        return "float16"
    if torch_dtype == torch.float32:
        return "float32"
    raise ValueError(f"Unsupported Generator export dtype: {torch_dtype}")


def _coerce_init_config(init_config: str | dict[str, Any] | None) -> dict[str, Any]:
    if init_config is None:
        raise ValueError(
            "generator_init_config is required to auto-export Generator init checkpoints. "
            "Set model.generator_init_config in scripts/configs/models/enactive_generator__*.yaml."
        )
    if isinstance(init_config, str):
        try:
            init_config = json.loads(init_config)
        except json.JSONDecodeError as exc:
            raise ValueError("generator_init_config must be a JSON-encoded mapping when passed as a string.") from exc
    if not isinstance(init_config, dict):
        raise TypeError(f"generator_init_config must be a mapping, got {type(init_config).__name__}")
    if "base" in init_config:
        raise ValueError("generator_init_config must be fully expanded; external base chains are not supported.")
    return deepcopy(init_config)


def _load_init_config_from_model_yaml(path: str) -> tuple[dict[str, Any], int, str | None]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Generator model config must be a mapping: {path}")
    model_cfg = data.get("model", data)
    if not isinstance(model_cfg, dict):
        raise ValueError(f"Generator model config has non-mapping 'model' section: {path}")
    action_dim = model_cfg.get("action_dim", 32)
    if isinstance(action_dim, bool) or not isinstance(action_dim, int) or action_dim <= 0:
        raise ValueError(f"Generator model.action_dim must be a positive integer: {path}")
    template = _coerce_init_config(model_cfg.get("generator_init_config"))
    validate_model_source_ownership({**model_cfg, "model_type": "generator", "generator_init_config": template})
    return template, action_dim, model_cfg.get("embodiment_tag")


def _load_action_horizon_from_data_yaml(path: str) -> int:
    with open(path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Generator Data config must be a mapping: {path}")
    data = payload.get("data", payload)
    if not isinstance(data, dict):
        raise ValueError(f"Generator Data config has non-mapping 'data' section: {path}")
    action_horizon = data.get("action_horizon")
    if isinstance(action_horizon, bool) or not isinstance(action_horizon, int) or action_horizon <= 0:
        raise ValueError(
            f"Generator Data config action_horizon must be a positive integer: {path}"
        )
    return int(action_horizon)


def retarget_generator_init_config(
    init_config: str | dict[str, Any] | None,
    *,
    action_dim: int,
    action_horizon: int,
    embodiment_tag: str | None = None,
) -> dict[str, Any]:
    """Bind Model action width and embodiment and the Data horizon to the export template."""

    spec = dict(_coerce_init_config(init_config))
    generator_template_structure(spec)
    inner = spec["generator_cfg"]["config"]
    inner.pop("action_dim", None)
    inner.pop("action_horizon", None)
    inner["diffusion_model_cfg"].pop("action_dim", None)
    spec.update(action_dim=action_dim, action_horizon=action_horizon)
    if embodiment_tag is not None:
        spec["embodiment_tag"] = embodiment_tag
    return _materialize_generator_init_config(spec)


def _materialize_generator_init_config(spec: dict[str, Any]) -> dict[str, Any]:
    from enactive.modeling.models.generator.backbone_config import CausalVideoActionGeneratorConfig

    spec["generator_cfg"] = normalize_generator_spec(
        spec["generator_cfg"], action_dim=spec.get("action_dim"), action_horizon=spec.get("action_horizon"),
    )
    inner = spec["generator_cfg"]["config"]
    inner.setdefault("train_architecture", "full")
    defaults = CausalVideoActionGeneratorConfig()
    for field in ("use_gradient_checkpointing", "tune_diffusion_model", "tune_projector"):
        inner.setdefault(field, getattr(defaults, field))
    return spec


def export_generator_init(
    *,
    output_dir: str,
    init_config: str | dict[str, Any] | None = None,
    dtype: str | None = None,
    torch_dtype: torch.dtype | None = None,
    max_shard_size: str = "5GB",
    tokenizer_path: str | None = None,
    wan22_dir: str | None = None,
    text_encoder_path: str | None = None,
    image_encoder_path: str | None = None,
    skip_weights: bool = False,
    online_policy_contract: str = "manipulation",
    verify: bool = False,
) -> str:
    """Export a self-contained Generator initialization checkpoint.

    The model class owns this source-weight mapping; training startup reaches it
    through ``GeneratorModel.export_init_checkpoint``.
    """

    out_dir = Path(output_dir).expanduser()
    dtype_name = dtype or _dtype_name(torch_dtype) or "bfloat16"
    resolved_dtype = _resolve_dtype(dtype_name)
    logger.info("Exporting Generator init: output=%s dtype=%s", out_dir, dtype_name)
    spec = _coerce_init_config(init_config)
    generator_template_structure(spec)
    cfg_kwargs = _materialize_generator_init_config(spec)

    if not skip_weights:
        from enactive.modeling.models.generator.checkpoint_loading import WAN_HF_REPO_ID, WAN22_HF_REPO_ID
        inner = cfg_kwargs["generator_cfg"]["config"]
        diffusion = inner["diffusion_model_cfg"]
        repo = {"i2v": WAN_HF_REPO_ID, "ti2v": WAN22_HF_REPO_ID}.get(diffusion.get("model_type"))
        if repo:
            diffusion.setdefault("diffusion_model_pretrained_repo", repo)
        if text_encoder_path:
            inner["text_encoder_cfg"]["text_encoder_pretrained_path"] = text_encoder_path
        if image_encoder_path:
            inner["image_encoder_cfg"]["image_encoder_pretrained_path"] = image_encoder_path
        resolved_wan22_dir = _resolve_wan22_dir(wan22_dir)
        if resolved_wan22_dir:
            logger.info("Using Generator Wan2.2 bundle: %s", resolved_wan22_dir)
        _fill_wan22_paths(cfg_kwargs, resolved_wan22_dir)

    torch._dynamo.config.recompile_limit = 800

    from enactive.modeling.models.generator import GeneratorModel
    from enactive.modeling.models.generator.config import GeneratorConfig

    config = GeneratorConfig(**cfg_kwargs)
    tokenizer_dir = _resolve_tokenizer(tokenizer_path)
    config.tokenizer_path = "."
    model = GeneratorModel(config, _skip_component_loading=skip_weights)
    model.to(dtype=resolved_dtype)
    model.eval()

    parts = _component_param_counts(model)
    total = sum(p.numel() for p in model.parameters())
    logger.info("Generator init parameter count: %.3fB (%s)", total / 1e9, parts)

    inner = model.config.generator_cfg.get("config", {})
    for sub, key in (
        ("diffusion_model_cfg", "diffusion_model_pretrained_path"),
        ("vae_cfg", "vae_pretrained_path"),
        ("text_encoder_cfg", "text_encoder_pretrained_path"),
        ("image_encoder_cfg", "image_encoder_pretrained_path"),
    ):
        if isinstance(inner.get(sub), dict) and inner[sub].get(key):
            inner[sub][key] = None

    inner["diffusion_model_cfg"].pop("diffusion_model_pretrained_repo", None)
    begin_policy_export(out_dir)
    assert_brand_neutral_checkpoint_payload(
        model.config.to_dict(),
        artifact_name="config.json",
    )
    model.save_pretrained(str(out_dir), max_shard_size=max_shard_size)

    if tokenizer_dir:
        copied = 0
        for fname in _TOKENIZER_FILES:
            src = os.path.join(tokenizer_dir, fname)
            if os.path.exists(src):
                shutil.copy2(src, str(out_dir / fname))
                copied += 1
        logger.info("Copied %d Generator tokenizer files from %s", copied, tokenizer_dir)
    else:
        logger.warning("Generator tokenizer dir not found; tokenizer files were not bundled.")
    write_policy_export_contract(
        out_dir,
        artifact_stage="initialization",
        action_horizon=(
            None
            if model.config.action_horizon is None
            else int(model.config.action_horizon)
        ),
        runtime={"online_policy_contract": online_policy_contract},
    )
    finalize_policy_checkpoint(out_dir, purpose="load")

    if verify:
        validation = validate_checkpoint_weights(model, out_dir)
        logger.info(
            "Validated Generator init checkpoint: %d tensors across %d shards",
            validation["tensor_count"],
            validation["shard_count"],
        )

    return str(out_dir)


def main() -> int:
    args = parse_args()
    init_config, action_dim, embodiment_tag = _load_init_config_from_model_yaml(args.model_config)
    action_horizon = _load_action_horizon_from_data_yaml(args.data_config)
    export_generator_init(
        output_dir=args.out_dir,
        init_config=retarget_generator_init_config(
            init_config,
            action_dim=action_dim,
            action_horizon=action_horizon,
            embodiment_tag=embodiment_tag,
        ),
        dtype=args.dtype,
        max_shard_size=args.max_shard_size,
        tokenizer_path=args.tokenizer_path,
        wan22_dir=args.wan22_dir,
        text_encoder_path=args.generator_text_encoder_path,
        image_encoder_path=args.generator_image_encoder_path,
        skip_weights=args.skip_weights,
        verify=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
