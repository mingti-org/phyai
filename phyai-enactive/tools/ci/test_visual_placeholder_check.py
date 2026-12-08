"""Count-only visual validation preserves native masks, scatter and gradients."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

from enactive.modeling.components.vlm.qwen3_vl import checked_visual_placeholder_mask


def native_mask(ids, hidden, features, *, token_id, modality):
    owner = SimpleNamespace(config=SimpleNamespace(image_token_id=90, video_token_id=91))
    kwargs = {"image_features" if token_id == 90 else "video_features": features}
    masks = Qwen3VLModel.get_placeholder_mask(owner, ids, inputs_embeds=hidden, **kwargs)
    return masks[0 if token_id == 90 else 1]


class NoFeatureGather(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func != torch.ops.aten.index.Tensor, "Validation must not gather embedding values"
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("token_id", [90, 91])
@pytest.mark.parametrize("case", ["mixed", "empty", "all"])
def test_count_only_matches_native_mask_scatter_and_gradients(dtype, token_id, case, device="cpu"):
    rng = torch.Generator().manual_seed(91)
    ids = torch.tensor([[0, 90, 91, 90, 5, 0], [3, 91, 90, 91, 91, 0]])
    if case == "empty":
        ids[ids == token_id] = 4
    elif case == "all":
        ids.fill_(token_id)
    # Noncontiguous hidden input is valid for the original count and scatter.
    hidden = torch.randn(2, 5, 6, dtype=dtype, generator=rng).transpose(1, 2)
    features = torch.randn(int((ids == token_id).sum()), 5, dtype=dtype, generator=rng)
    upstream = torch.randn(hidden.shape, dtype=dtype, generator=rng)
    ids, hidden, features, upstream = (value.to(device) for value in (ids, hidden, features, upstream))
    results = []
    for implementation in (native_mask, checked_visual_placeholder_mask):
        x = hidden.detach().clone().requires_grad_(True)
        f = features.detach().clone().requires_grad_(True)
        state = torch.get_rng_state().clone()
        with NoFeatureGather() if implementation is checked_visual_placeholder_mask else torch.no_grad():
            mask = implementation(ids, x, f, token_id=token_id, modality="Image" if token_id == 90 else "Video")
        assert torch.equal(state, torch.get_rng_state())
        output = x.masked_scatter(mask, f)
        loss = (output.float() * upstream.float()).square().sum()
        loss.backward()
        results.append((mask, output.detach(), x.grad, f.grad))
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)


@pytest.mark.parametrize("token_id", [90, 91])
@pytest.mark.parametrize("extra", [-1, 1])
def test_wrong_feature_count_still_raises(token_id, extra):
    ids = torch.tensor([[token_id, 3, token_id]])
    hidden, features = torch.zeros(1, 3, 4), torch.zeros(2 + extra, 4)
    for implementation in (native_mask, checked_visual_placeholder_mask):
        with pytest.raises(ValueError, match="features and .* tokens do not match"):
            implementation(ids, hidden, features, token_id=token_id, modality="Image" if token_id == 90 else "Video")


def test_shared_qwen35_builder_retains_image_video_and_empty_checks():
    from enactive.modeling.components.vlm.qwen3_5 import Qwen35Model

    owner = SimpleNamespace(config=SimpleNamespace(image_token_id=90, video_token_id=91))
    for ids in (torch.tensor([[90, 91, 91, 0], [90, 5, 0, 0]]), torch.zeros(2, 4, dtype=torch.long)):
        hidden = torch.zeros(2, 4, 5)
        for token_id, name in ((90, "image"), (91, "video")):
            count = int((ids == token_id).sum())
            features = torch.zeros(count, 5)
            native = Qwen35Model.get_placeholder_mask(owner, ids, inputs_embeds=hidden,
                                                      **{f"{name}_features": features})
            actual = checked_visual_placeholder_mask(ids, hidden, features, token_id=token_id, modality=name.title())
            assert torch.equal(actual, native[0 if name == "image" else 1])
            wrong = torch.zeros(count + 1, 5)
            with pytest.raises(ValueError):
                Qwen35Model.get_placeholder_mask(owner, ids, inputs_embeds=hidden, **{f"{name}_features": wrong})
            with pytest.raises(ValueError):
                checked_visual_placeholder_mask(ids, hidden, wrong, token_id=token_id, modality=name.title())


def temporal_placeholder_pair(device="cpu", dtype=torch.float32):
    from tools.ci.test_qwen3_cpu_positions import context_position_pair

    calls = []
    def first_native_then_count(*args, **kwargs):
        implementation = native_mask if not calls else checked_visual_placeholder_mask
        calls.append(implementation)
        return implementation(*args, **kwargs)

    with patch("enactive.modeling.components.vlm.qwen3_vl.checked_visual_placeholder_mask", first_native_then_count):
        context_position_pair(device=device, dtype=dtype)
    assert calls == [native_mask, checked_visual_placeholder_mask]
    return {"temporal_visual_text_outputs_masks_parameter_gradients_exact": True}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_temporal_context_outputs_and_parameter_gradients_match_native_check(dtype):
    temporal_placeholder_pair(dtype=dtype)
