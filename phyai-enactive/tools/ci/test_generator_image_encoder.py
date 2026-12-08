from __future__ import annotations

import pytest
import torch

from enactive.modeling.models.generator import image_encoder


def _small_image_encoder(monkeypatch, arch):
    monkeypatch.setitem(image_encoder._CLIP_CONFIGS, arch, {
        "image_size": 8, "patch_size": 2, "dim": 16, "num_heads": 2,
        "num_layers": 3, "out_dim": 8,
    })
    return image_encoder.WanImageEncoder(clip_arch=arch)


@pytest.mark.parametrize("arch", ["vit_h_14", "vit_l_14"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_visual_encoder_roundtrip_preserves_variable_resolution_features(monkeypatch, arch, dtype):
    torch.manual_seed(7)
    model = _small_image_encoder(monkeypatch, arch).to(dtype).eval()
    frames = [torch.randn(2, 3, 5, 7), torch.randn(1, 3, 8, 10)]
    result = model.encode_image(frames)
    assert result.shape == (3, 17, 16)
    assert result.dtype == dtype
    assert torch.isfinite(result).all()
    assert all(name.startswith("model.visual.") for name in model.state_dict())

    restored = _small_image_encoder(monkeypatch, arch).to(dtype).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored.encode_image(frames), result, rtol=0, atol=0)
    result.float().square().mean().backward()
    assert model.model.visual.patch_embedding.weight.grad.abs().sum() > 0
    assert model.model.visual.transformer[0].attn.to_qkv.weight.grad.abs().sum() > 0
    assert model.model.visual.transformer[-1].attn.to_qkv.weight.grad is None


@pytest.mark.parametrize("damage", [None, "missing", "unexpected"])
def test_source_import_discards_only_unused_clip_text_and_scale(monkeypatch, damage):
    from tools.dreamzero import checkpoint_import

    model = torch.nn.Module()
    model.generator = torch.nn.Module()
    model.generator.image_encoder = _small_image_encoder(monkeypatch, "vit_h_14")
    source = {"vla.core." + name: value for name, value in model.state_dict().items()}
    source["vla.core.generator.image_encoder.model.textual.token_embedding.weight"] = torch.ones(2, 2)
    source["vla.core.generator.image_encoder.model.log_scale"] = torch.ones(())
    if damage == "missing":
        del source["vla.core.generator.image_encoder.model.visual.patch_embedding.weight"]
    elif damage == "unexpected":
        source["vla.core.generator.image_encoder.model.unknown.weight"] = torch.ones(2)

    monkeypatch.setattr(checkpoint_import, "_load_raw_config", lambda path: {})
    monkeypatch.setattr(checkpoint_import, "_source_config_to_generator_config", lambda raw: None)
    monkeypatch.setattr(checkpoint_import, "_load_state_dict", lambda path: source)
    monkeypatch.setattr(checkpoint_import, "GeneratorModel", lambda *args, **kwargs: model)
    if damage:
        with pytest.raises(RuntimeError, match=f"DreamZero source checkpoint.*{damage}"):
            checkpoint_import.load_dreamzero_checkpoint("source")
    else:
        assert checkpoint_import.load_dreamzero_checkpoint("source") is model


def test_native_image_checkpoint_does_not_silently_ignore_removed_scale(monkeypatch):
    model = _small_image_encoder(monkeypatch, "vit_h_14")
    with pytest.raises(RuntimeError, match="model.log_scale"):
        model.load_state_dict({**model.state_dict(), "model.log_scale": torch.ones(())}, strict=True)
