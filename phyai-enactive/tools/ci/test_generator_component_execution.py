from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from enactive.modeling.models.generator.causal_video_action_generator import CausalVideoActionGenerator
from enactive.modeling.models.generator.causal_video_dit import CausalWanModel


@pytest.fixture(autouse=True)
def torch_attention(monkeypatch):
    monkeypatch.setenv("ATTENTION_BACKEND", "torch")


def _model(
    *,
    concatenate: bool,
    z_dim: int,
    text_dim: int,
    clip_dim: int,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> CausalWanModel:
    return CausalWanModel(
        model_type="i2v" if concatenate else "ti2v",
        dim=24,
        ffn_dim=32,
        freq_dim=16,
        text_dim=text_dim,
        clip_dim=clip_dim,
        in_dim=2 * z_dim + 4 if concatenate else z_dim,
        out_dim=z_dim,
        concat_first_frame_latent=concatenate,
        num_heads=2,
        num_layers=1,
        text_len=3,
        frame_seqlen=4,
        patch_size=patch_size,
        num_action_per_block=2,
        num_state_per_block=1,
        action_dim=3,
        max_state_dim=4,
        hidden_size=8,
        max_chunk_size=2,
    )


@pytest.mark.parametrize("concatenate", [False, True], ids=["latent", "first-frame"])
@pytest.mark.parametrize("z_dim", [16, 48])
@pytest.mark.parametrize("text_dim", [4096, 1024])
@pytest.mark.parametrize("clip_dim", [1280, 1024])
def test_component_combinations_train_and_cached_inference(
    concatenate, z_dim, text_dim, clip_dim,
):
    """Real DiT execution across both conditioning modes and all four width axes."""
    torch.manual_seed(7)
    model = _model(concatenate=concatenate, z_dim=z_dim, text_dim=text_dim, clip_dim=clip_dim)
    model.gradient_checkpointing = False
    torch.nn.init.normal_(model.head.head.weight, std=0.01)
    latents = torch.randn(1, z_dim, 2, 3, 3)
    conditioning = torch.randn(1, z_dim + 4, 2, 3, 3)
    context = torch.randn(1, 3, text_dim)
    image = torch.randn(1, 257, clip_dim)
    actions = torch.randn(1, 2, 3)
    state = torch.randn(1, 1, 4)
    ids = torch.zeros(1, dtype=torch.long)
    video, action = model(
        latents,
        timestep=torch.ones(1, 2),
        timestep_action=torch.ones(1, 2),
        context=context,
        seq_len=8,
        y=conditioning,
        clip_feature=image,
        clean_x=latents,
        action=actions,
        state=state,
        embodiment_id=ids,
    )
    assert video.shape == latents.shape
    assert action.shape == actions.shape
    (video.square().mean() + action.square().mean()).backward()
    for projection in (model.patch_embedding, model.text_embedding[0], model.img_emb.proj[1]):
        assert projection.weight.grad is not None
        assert torch.isfinite(projection.weight.grad).all()
        assert projection.weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        reference, reference_action, caches = model(
            latents[:, :, :1],
            timestep=torch.zeros(1, 1),
            context=context,
            seq_len=4,
            y=conditioning[:, :, :1],
            clip_feature=image,
            kv_cache=[torch.empty(2, 1, 0, 2, 12)],
            crossattn_cache=[],
            current_start_frame=0,
        )
        initial_caches = [cache.clone() for cache in caches]
        inference_inputs = dict(
            timestep=torch.ones(1, 1),
            context=context,
            seq_len=4,
            y=conditioning[:, :, 1:],
            clip_feature=image,
            kv_cache=caches,
            crossattn_cache=[],
            current_start_frame=1,
            action=actions,
            timestep_action=torch.ones(1, 2),
            state=state,
            embodiment_id=ids,
        )
        prediction, sampled_action, updated_caches = model(
            latents[:, :, 1:],
            **inference_inputs,
        )
        repeated_video, repeated_action, _ = model(latents[:, :, 1:], **inference_inputs)
    for initial, cache in zip(initial_caches, caches):
        torch.testing.assert_close(cache, initial, rtol=0, atol=0)
    torch.testing.assert_close(prediction, repeated_video, rtol=0, atol=0)
    torch.testing.assert_close(sampled_action, repeated_action, rtol=0, atol=0)
    assert reference.shape == prediction.shape == latents[:, :, :1].shape
    assert reference_action is None
    assert sampled_action.shape == actions.shape
    assert updated_caches[0].shape[2] == 8
    assert torch.isfinite(prediction).all()


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("patch_size,height,width", [((1, 2, 2), 3, 3), ((1, 3, 2), 5, 3)])
def test_spatial_padding_preserves_every_latent_and_checkpoint_gradients(
    checkpointing, patch_size, height, width,
):
    torch.manual_seed(11)
    model = _model(concatenate=False, z_dim=16, text_dim=8, clip_dim=8, patch_size=patch_size)
    model.gradient_checkpointing = checkpointing
    # A nonzero head makes boundary gradient coverage observable on the first step.
    torch.nn.init.normal_(model.head.head.weight, std=0.01)
    latents = torch.randn(1, 16, 2, height, width, requires_grad=True)
    video, action = model(
        latents,
        timestep=torch.ones(1, 2),
        timestep_action=None,
        context=torch.randn(1, 3, 8),
        seq_len=8,
        clip_feature=torch.randn(1, 257, 8),
        clean_x=latents,
    )
    assert video.shape == latents.shape
    assert action is None
    video.square().mean().backward()
    assert latents.grad is not None
    assert torch.isfinite(latents.grad).all()
    assert latents.grad[..., -1, :].abs().sum() > 0
    assert latents.grad[..., :, -1].abs().sum() > 0


def test_stale_spatial_layout_fails_before_attention():
    model = _model(concatenate=False, z_dim=16, text_dim=8, clip_dim=8)
    with pytest.raises(ValueError, match="produces 6 tokens per frame"):
        model._patchify_video(torch.zeros(1, 16, 2, 3, 5), None)


def test_video_only_local_attention_writes_the_first_frame(monkeypatch):
    model = _model(concatenate=False, z_dim=16, text_dim=8, clip_dim=8)
    attention = model.blocks[0].self_attn
    query = torch.randn(1, 8, 2, 12)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    expected = attention.attn(query[:, :4], key[:, :4], value[:, :4])
    # Poison fresh output buffers so a missing assignment fails deterministically.
    monkeypatch.setattr(torch, "empty_like", lambda tensor: torch.full_like(tensor, float("nan")))
    actual = attention._blockwise_causal_flash_attn(query, key, value, 4)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual[:, :4], expected)


def test_shared_video_resize_preserves_frame_and_channel_identity():
    values = torch.arange(12.0).reshape(2, 3, 2, 1, 1)
    videos = values.expand(2, 3, 2, 4, 6)
    owner = SimpleNamespace(config=SimpleNamespace(target_video_height=2, target_video_width=3))
    resized = CausalVideoActionGenerator._resize_video(owner, videos)
    torch.testing.assert_close(resized, values.expand(2, 3, 2, 2, 3), rtol=0, atol=0)
    owner.config = SimpleNamespace(target_video_height=None, target_video_width=None)
    assert CausalVideoActionGenerator._resize_video(owner, videos) is videos


def test_temporal_patching_rejects_incompatible_action_clock():
    with pytest.raises(ValueError, match="Temporal patch_size must be 1"):
        _model(concatenate=False, z_dim=16, text_dim=8, clip_dim=8, patch_size=(2, 2, 2))


@pytest.mark.parametrize("z_dim,stride", [(16, 8), (48, 16)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_vae_normalization_uses_execution_device_and_dtype(monkeypatch, z_dim, stride, dtype):
    from enactive.modeling.models.generator import video_vae

    # Retain the real causal encoders/decoders and compression factors at tiny widths.
    implementation = video_vae.VideoVAE_ if z_dim == 16 else video_vae.VideoVAE38_
    implementation_name = "VideoVAE_" if z_dim == 16 else "VideoVAE38_"

    def tiny_vae(*, z_dim, **kwargs):
        options = {"dim": 4, "z_dim": z_dim, "num_res_blocks": 1}
        if stride == 16:
            options["dec_dim"] = 4
        return implementation(**options)

    monkeypatch.setattr(video_vae, implementation_name, tiny_vae)
    constructor = video_vae.WanVideoVAE if z_dim == 16 else video_vae.WanVideoVAE38
    vae = constructor().to(device="cpu", dtype=dtype)
    assert vae.mean.device.type == vae.std.device.type == "cpu"
    assert not {"mean", "std", "scale"}.intersection(vae.state_dict())
    video = torch.randn(1, 3, 5, 32, 48, dtype=dtype, requires_grad=True)
    latent = vae.encode(video)
    assert latent.shape == (1, z_dim, 2, 32 // stride, 48 // stride)
    assert latent.dtype == dtype and latent.device == video.device
    reconstructed = vae.decode(latent)
    assert reconstructed.shape == video.shape
    assert reconstructed.dtype == dtype and reconstructed.device == video.device
    assert torch.isfinite(reconstructed).all()
    reconstructed.square().mean().backward()
    assert torch.isfinite(video.grad).all() and video.grad.abs().sum() > 0
