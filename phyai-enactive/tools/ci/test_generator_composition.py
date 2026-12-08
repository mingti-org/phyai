"""Generator compositions resolve before weights and preserve their checkpoint contract."""

from copy import deepcopy
from itertools import product
from pathlib import Path

import pytest
import torch
import yaml

from enactive.core.config.validation import validate_config_bundle
from enactive.modeling.models.generator.composition import normalize_generator_structure
from enactive.modeling.models.generator.config import GeneratorConfig
from enactive.modeling.models.generator.causal_video_dit import CausalWanModel

ROOT = Path(__file__).resolve().parents[2]
PRESETS = sorted((ROOT / "scripts/configs/models").glob("enactive_generator__*.yaml"))
AXES = list(product(("i2v", "ti2v"), (4096, 1024), ("vit_h_14", "vit_l_14"), ("wan_video_vae", "wan_video_vae_38")))


def config_for(model_type="i2v", text_dim=4096, clip_arch="vit_h_14", vae="wan_video_vae"):
    return {
        "component_type": "causal_video_action_generator_config",
        "action_dim": 4,
        "action_horizon": 2,
        "num_frames": 9,
        "num_frame_per_block": 2,
        "target_video_height": 32,
        "target_video_width": 64,
        "train_architecture": "full",
        "diffusion_model_cfg": {
            "component_type": "causal_wan_model",
            "model_type": model_type,
            "concat_first_frame_latent": model_type == "i2v",
            "dim": 24,
            "ffn_dim": 48,
            "freq_dim": 8,
            "num_heads": 2,
            "num_layers": 1,
            "max_state_dim": 4,
            "hidden_size": 8,
            "text_len": 3,
            "num_action_per_block": 2,
        },
        "text_encoder_cfg": {"component_type": "wan_text_encoder", "dim": text_dim},
        "image_encoder_cfg": {"component_type": "wan_image_encoder", "clip_arch": clip_arch},
        "vae_cfg": {"component_type": vae},
    }


def bundle(inner):
    inner = deepcopy(inner)
    action_dim = inner.pop("action_dim")
    inner.pop("action_horizon", None)
    inner.pop("train_architecture", None)
    return {
        "model": {
            "model_type": "generator",
            "action_dim": action_dim,
            "generator_init_config": {
                "generator_cfg": {"component_type": "causal_video_action_generator", "config": inner}
            },
        }
    }


@pytest.mark.parametrize("model_type,text_dim,clip_arch,vae", AXES)
def test_all_component_combinations_resolve_and_execute_interfaces(model_type, text_dim, clip_arch, vae):
    original = config_for(model_type, text_dim, clip_arch, vae)
    before = deepcopy(original)
    assert not validate_config_bundle(model_config=bundle(original), repo=ROOT).errors
    resolved = normalize_generator_structure(original)
    assert original == before
    assert normalize_generator_structure(resolved) == resolved
    dm = dict(resolved["diffusion_model_cfg"])
    dm.pop("component_type")
    model = CausalWanModel(**dm)
    factor = 8 if vae == "wan_video_vae" else 16
    z = 16 if vae == "wan_video_vae" else 48
    h, w = 32 // factor, 64 // factor
    latents = torch.randn(1, z, 1, h, w)
    conditions = torch.randn(1, z + 4, 1, h, w)
    video_input = torch.cat((latents, conditions), dim=1) if model_type == "i2v" else latents
    video = model.patch_embedding(video_input).flatten(2).transpose(1, 2)
    text = model.text_embedding(torch.randn(1, 3, text_dim)).mean(1, keepdim=True)
    clip_width = 1280 if clip_arch == "vit_h_14" else 1024
    image = model.img_emb(torch.randn(1, 257, clip_width)).mean(1, keepdim=True)
    prediction = model.unpatchify(model.head.head(video + text + image), torch.tensor([1, h // 2, w // 2]))
    assert prediction.shape == latents.shape
    prediction.square().mean().backward()
    assert model.patch_embedding.weight.grad is not None
    assert model.text_embedding[0].weight.grad is not None
    assert model.img_emb.proj[1].weight.grad is not None
    assert video.shape[1] == dm["frame_seqlen"]
    cfg = GeneratorConfig(
        generator_cfg={"component_type": "causal_video_action_generator", "config": original},
        action_dim=4,
        action_horizon=2,
    )
    restored = GeneratorConfig.from_dict(cfg.to_dict())
    assert restored.generator_cfg == cfg.generator_cfg


@pytest.mark.parametrize("field", ["in_dim", "out_dim", "text_dim", "clip_dim", "frame_seqlen", "num_frame_per_block", "action_dim"])
def test_source_validator_rejects_even_matching_resolved_bindings(field):
    inner = config_for("ti2v", vae="wan_video_vae_38")
    inner["diffusion_model_cfg"][field] = normalize_generator_structure(inner)["diffusion_model_cfg"][field]
    errors = validate_config_bundle(model_config=bundle(inner), repo=ROOT).errors
    assert errors and any(field in issue.message for issue in errors)


def test_native_video_source_requires_a_frame_token_count():
    inner = config_for()
    inner.pop("target_video_height")
    inner.pop("target_video_width")
    assert any("frame_seqlen" in issue.message for issue in validate_config_bundle(model_config=bundle(inner), repo=ROOT).errors)
    inner["diffusion_model_cfg"]["frame_seqlen"] = 8
    assert not validate_config_bundle(model_config=bundle(inner), repo=ROOT).errors


@pytest.mark.parametrize("field,value", [("qformer_cfg", {}), ("vl_self_attention_cfg", {}), ("typo_option", True)])
def test_static_validator_rejects_unconsumed_generator_fields(field, value):
    inner = config_for()
    inner[field] = value
    errors = validate_config_bundle(model_config=bundle(inner), repo=ROOT).errors
    assert errors and any(field in issue.message for issue in errors)


@pytest.mark.parametrize(
    "field,value", [("state_input_mode", "und"), ("state_input_mode", "both"), ("understander_backend", "qwen3_vl")]
)
def test_generator_rejects_unused_vlm_state_routes(field, value):
    config = bundle(config_for())
    config["model"][field] = value
    assert validate_config_bundle(model_config=config, repo=ROOT).errors


@pytest.mark.parametrize("path", PRESETS, ids=lambda path: path.stem)
def test_generator_presets_share_resolved_structure(path):
    config = yaml.safe_load(path.read_text())
    assert not validate_config_bundle(model_config=config, repo=ROOT).errors
    model = config["model"]
    resolved = GeneratorConfig(**model["generator_init_config"], action_dim=model["action_dim"]).generator_cfg["config"]
    normalized = resolved["diffusion_model_cfg"]
    assert normalized["action_dim"] == resolved["action_dim"] == model["action_dim"]
    assert normalized["num_frame_per_block"] == resolved["num_frame_per_block"]
    assert normalized["in_dim"] == (36 if normalized["model_type"] == "i2v" else 48)
    assert normalized["frame_seqlen"] == (880 if normalized["model_type"] == "i2v" else 50)


def test_odd_latent_spatial_layout_uses_padded_patch_count():
    inner = config_for(vae="wan_video_vae_38")
    inner.update(target_video_height=48, target_video_width=80)
    resolved = normalize_generator_structure(inner)
    assert resolved["diffusion_model_cfg"]["frame_seqlen"] == 6
    inner["target_video_height"] = 47
    with pytest.raises(ValueError, match="VAE spatial stride"):
        normalize_generator_structure(inner)


@pytest.mark.parametrize("model_type,vae", [("i2v", "wan_video_vae_38"), ("ti2v", "wan_video_vae")])
def test_local_prior_selection_is_independent_of_vae_width(model_type, vae, tmp_path, monkeypatch):
    from enactive.modeling.models.generator import model as model_module
    from enactive.modeling.models.generator.init_export import _fill_wan22_paths

    wan21, wan22 = tmp_path / "wan21", tmp_path / "wan22"
    wan21.mkdir()
    wan22.mkdir()
    for filename in model_module._DEFAULT_WAN21_BUNDLE_FILES.values():
        if filename:
            (wan21 / filename).touch()
    (wan22 / "Wan2.2_VAE.pth").touch()
    monkeypatch.setattr(model_module, "_resolve_wan21_bundle", lambda: str(wan21))
    inner = config_for(model_type, text_dim=1024, clip_arch="vit_l_14", vae=vae)
    inner["diffusion_model_cfg"]["diffusion_model_pretrained_repo"] = (
        "Wan-AI/Wan2.1-I2V-14B-480P" if model_type == "i2v" else "Wan-AI/Wan2.2-TI2V-5B"
    )
    cfg = {"generator_cfg": {"component_type": "causal_video_action_generator", "config": inner}}
    _fill_wan22_paths(cfg, str(wan22))
    before = deepcopy(cfg["generator_cfg"])
    selected = model_module._inject_local_pretrained_paths(cfg["generator_cfg"])["config"]
    assert cfg["generator_cfg"] == before
    assert selected["diffusion_model_cfg"]["diffusion_model_pretrained_path"] == str(
        wan21 if model_type == "i2v" else wan22
    )
    assert selected["vae_cfg"]["vae_pretrained_path"] == str(
        wan22 / "Wan2.2_VAE.pth" if vae == "wan_video_vae_38" else wan21 / "Wan2.1_VAE.pth"
    )
    assert not selected["text_encoder_cfg"].get("text_encoder_pretrained_path")
    assert not selected["image_encoder_cfg"].get("image_encoder_pretrained_path")
