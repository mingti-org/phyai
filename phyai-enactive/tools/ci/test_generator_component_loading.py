from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from enactive.modeling.models.generator.causal_video_dit import CausalWanModel
from enactive.modeling.models.generator.checkpoint_loading import (
    WAN22_HF_REPO_ID,
    ensure_file,
    load_diffusion_prior,
    load_wan_component_weights,
)


def _model(*, concatenate: bool, z_dim: int, text_dim: int = 8, clip_dim: int = 8) -> CausalWanModel:
    return CausalWanModel(
        model_type="i2v" if concatenate else "ti2v",
        dim=16, ffn_dim=32, freq_dim=16, num_heads=2, num_layers=1,
        in_dim=2 * z_dim + 4 if concatenate else z_dim,
        out_dim=z_dim, text_dim=text_dim, clip_dim=clip_dim,
        hidden_size=12, max_state_dim=4, action_dim=3,
        concat_first_frame_latent=concatenate,
    )


@pytest.mark.parametrize("concatenate", [True, False])
@pytest.mark.parametrize("z_dim", [16, 48])
@pytest.mark.parametrize("text_dim", [8, 12])
@pytest.mark.parametrize("clip_dim", [8, 12])
def test_component_prior_import_preserves_core_and_reinitializes_changed_interfaces(
    concatenate, z_dim, text_dim, clip_dim,
):
    torch.manual_seed(7)
    source = _model(concatenate=concatenate, z_dim=16 if concatenate else 48)
    source_state = {
        name: torch.full_like(tensor, 0.125)
        for name, tensor in source.state_dict().items()
        if not name.startswith(("state_encoder.", "action_encoder.", "action_decoder."))
    }
    if not concatenate:
        # The TI2V video prior has no image-conditioning path.
        source_state = {
            name: tensor for name, tensor in source_state.items()
            if not name.startswith("img_emb.")
            and not any(part in name for part in (".k_img.", ".v_img.", ".norm_k_img."))
        }
    target = _model(concatenate=concatenate, z_dim=z_dim, text_dim=text_dim, clip_dim=clip_dim)
    initial = {name: tensor.clone() for name, tensor in target.state_dict().items()}
    initialized = load_diffusion_prior(target, source_state)
    assert {"action_encoder", "action_decoder", "state_encoder"} <= set(initialized)
    assert ("patch_embedding" in initialized) == (z_dim != (16 if concatenate else 48))
    assert ("head.head" in initialized) == ("patch_embedding" in initialized)
    assert ("text_embedding.0" in initialized) == (text_dim != 8)
    assert ("img_emb" in initialized) == (clip_dim != 8 or not concatenate)
    for name, tensor in target.state_dict().items():
        preserved = any(name.startswith(module + ".") for module in initialized)
        expected = initial[name] if preserved else source_state[name]
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)

    patches = target.patch_embedding(torch.randn(1, target.in_dim, 1, 4, 4))
    text = target.text_embedding(torch.randn(1, 2, text_dim))
    image = target.img_emb(torch.randn(1, 2, clip_dim))
    video = target.head.head(patches.flatten(2).transpose(1, 2))
    assert video.shape == (1, 4, 4 * z_dim)
    (patches.square().mean() + text.square().mean() + image.square().mean() + video.square().mean()).backward()
    for name in initialized:
        if name in {"patch_embedding", "head.head", "text_embedding.0", "img_emb"}:
            assert all(parameter.grad is not None for parameter in target.get_submodule(name).parameters())


@pytest.mark.parametrize("damage", ["missing", "mismatched", "unexpected", "partial_extension"])
def test_import_rejects_incompatible_core_or_partial_extensions_before_mutation(damage):
    target = _model(concatenate=True, z_dim=16)
    initial = {name: tensor.clone() for name, tensor in target.state_dict().items()}
    source = {name: torch.full_like(tensor, 0.125) for name, tensor in initial.items()}
    core_key = "blocks.0.ffn.0.weight"
    if damage == "missing":
        del source[core_key]
    elif damage == "mismatched":
        source[core_key] = source[core_key][:1]
    elif damage == "unexpected":
        source["unexpected.weight"] = torch.ones(1)
    else:
        del source["action_encoder.W1.W"]
    with pytest.raises(RuntimeError, match="Generator video prior.*incompatible"):
        load_diffusion_prior(target, source)
    for name, tensor in target.state_dict().items():
        torch.testing.assert_close(tensor, initial[name], rtol=0, atol=0)


def test_explicit_missing_component_path_does_not_download_another_prior(tmp_path):
    def unexpected_download(*args):
        pytest.fail("An explicit missing path must fail without downloading a different prior")

    with pytest.raises(FileNotFoundError, match="Configured component weights"):
        ensure_file(str(tmp_path / "missing.pth"), "default.pth", downloader=unexpected_download)


def _saved_components(tmp_path, model):
    model.diffusion_model_pretrained_repo = WAN22_HF_REPO_ID
    text = torch.nn.Linear(2, 2)
    text.dim = 4096
    text.text_encoder_pretrained_path = str(tmp_path / "text.pth")
    torch.save(text.state_dict(), text.text_encoder_pretrained_path)
    image = SimpleNamespace(model=torch.nn.Linear(2, 2), clip_arch="vit_h_14")
    image.image_encoder_pretrained_path = str(tmp_path / "image.pth")
    image_state = {
        **image.model.state_dict(), "textual.unused.weight": torch.ones(2), "log_scale": torch.ones(()),
    }
    torch.save(image_state, image.image_encoder_pretrained_path)
    vae = SimpleNamespace(model=torch.nn.Linear(2, 2), z_dim=16)
    vae.vae_pretrained_path = str(tmp_path / "vae.pth")
    torch.save(vae.model.state_dict(), vae.vae_pretrained_path)
    return SimpleNamespace(text_encoder=text, image_encoder=image, vae=vae, model=model)


def test_component_loader_uses_declared_dit_source_after_vae_exchange(tmp_path):
    model = _model(concatenate=False, z_dim=16)
    model.diffusion_model_pretrained_repo = WAN22_HF_REPO_ID
    source = _model(concatenate=False, z_dim=48)
    shard_name = "prior.safetensors"
    save_file(source.state_dict(), str(tmp_path / shard_name))
    index_name = "diffusion_pytorch_model.safetensors.index.json"
    (tmp_path / index_name).write_text(json.dumps({
        "weight_map": {name: shard_name for name in source.state_dict()},
    }))
    generator = _saved_components(tmp_path, model)
    calls = []

    def download(filename, repo_id):
        calls.append((filename, repo_id))
        return str(tmp_path / filename)

    initialized = load_wan_component_weights(generator, downloader=download)
    assert calls == [(index_name, WAN22_HF_REPO_ID), (shard_name, WAN22_HF_REPO_ID)]
    assert {"patch_embedding", "head.head"} <= set(initialized)
    torch.testing.assert_close(model.blocks[0].ffn[0].weight, source.blocks[0].ffn[0].weight, rtol=0, atol=0)


@pytest.mark.parametrize("component", ["text_encoder", "image_encoder"])
def test_small_encoders_require_matching_weights_before_any_download(tmp_path, component):
    generator = _saved_components(tmp_path, _model(concatenate=True, z_dim=16))
    if component == "text_encoder":
        generator.text_encoder.dim = 1024
        generator.text_encoder.text_encoder_pretrained_path = None
    else:
        generator.image_encoder.clip_arch = "vit_l_14"
        generator.image_encoder.image_encoder_pretrained_path = None

    def unexpected_download(*args):
        pytest.fail("Small encoders must not download default XXL/H weights")

    with pytest.raises(ValueError, match=f"{component}_pretrained_path"):
        load_wan_component_weights(generator, downloader=unexpected_download)


@pytest.mark.parametrize("damage", ["missing", "unexpected"])
def test_image_encoder_rejects_incomplete_or_unknown_visual_weights(tmp_path, damage):
    generator = _saved_components(tmp_path, _model(concatenate=True, z_dim=16))
    state = generator.image_encoder.model.state_dict()
    if damage == "missing":
        del state["weight"]
    else:
        state["unknown.weight"] = torch.ones(2)
    torch.save(state, generator.image_encoder.image_encoder_pretrained_path)
    with pytest.raises(RuntimeError, match=f"Generator image encoder.*{damage}"):
        load_wan_component_weights(generator)


def test_dit_source_is_required_before_component_downloads(tmp_path):
    generator = _saved_components(tmp_path, _model(concatenate=False, z_dim=16))
    generator.model.diffusion_model_pretrained_repo = None

    def unexpected_download(*args):
        pytest.fail("Missing DiT initialization source must fail before downloads")

    with pytest.raises(ValueError, match="diffusion_model_pretrained_path or diffusion_model_pretrained_repo"):
        load_wan_component_weights(generator, downloader=unexpected_download)
