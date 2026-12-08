from types import SimpleNamespace

import pytest
import torch

from enactive.modeling.components.vlm.context import _placeholder_mask_from_token_id
from enactive.modeling.components.vlm.paligemma import PaliGemmaUndContextBuilder


def test_paligemma_placeholder_mask_matches_image_tokens_without_hf_helper():
    core_model = SimpleNamespace(config=SimpleNamespace(image_token_id=257152))
    input_ids = torch.tensor([[257152, 257152, 11, 0], [3, 257152, 9, 0]])
    inputs_embeds = torch.zeros(2, 4, 6)
    image_features = torch.randn(3, 6)

    mask = _placeholder_mask_from_token_id(core_model, input_ids, inputs_embeds, image_features)

    assert mask.shape == inputs_embeds.shape
    assert mask.dtype is torch.bool
    assert mask[..., 0].tolist() == [[True, True, False, False], [False, True, False, False]]
    scattered = inputs_embeds.masked_scatter(mask, image_features)
    torch.testing.assert_close(scattered[0, :2], image_features[:2])
    torch.testing.assert_close(scattered[1, 1], image_features[2])


def test_paligemma_placeholder_mask_rejects_feature_count_mismatch():
    core_model = SimpleNamespace(config=SimpleNamespace(image_token_id=17))
    input_ids = torch.tensor([[17, 0, 17]])
    with pytest.raises(ValueError, match="Image features and image tokens do not match"):
        _placeholder_mask_from_token_id(core_model, input_ids, torch.zeros(1, 3, 4), torch.zeros(3, 4))


def test_paligemma_image_row_scatter_preserves_embeddings_and_gradients():
    builder = object.__new__(PaliGemmaUndContextBuilder)
    core_model = SimpleNamespace(config=SimpleNamespace(image_token_id=17))
    input_ids = torch.tensor([[17, 1, 17, 0], [3, 17, 9, 0]])
    embeddings = torch.randn(2, 4, 6, requires_grad=True)
    features = torch.randn(3, 1, 6, requires_grad=True)
    expected_mask = _placeholder_mask_from_token_id(core_model, input_ids, embeddings, features)
    expected = embeddings.masked_scatter(expected_mask, features)
    actual, mask = builder.scatter_image_features(
        core_model=core_model,
        input_ids=input_ids,
        inputs_embeds=embeddings,
        image_features=features,
    )
    torch.testing.assert_close(mask, expected_mask[..., 0])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.randn_like(embeddings)
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual, (embeddings, features), upstream),
        torch.autograd.grad(expected, (embeddings, features), upstream),
        strict=True,
    ):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    with pytest.raises(ValueError, match="Image features and image tokens do not match"):
        builder.scatter_image_features(
            core_model=core_model,
            input_ids=input_ids,
            inputs_embeds=embeddings,
            image_features=features[:2],
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires CUDA")
def test_paligemma_image_row_scatter_replays_new_positions_and_gradients():
    builder = object.__new__(PaliGemmaUndContextBuilder)
    core_model = SimpleNamespace(config=SimpleNamespace(image_token_id=17))
    ids = torch.tensor([[17, 1, 17, 0], [3, 17, 9, 0]], device="cuda")
    embeddings = torch.randn(2, 4, 6, device="cuda", requires_grad=True)
    features = torch.randn(3, 1, 6, device="cuda", requires_grad=True)
    upstream = torch.randn_like(embeddings)

    def run():
        output, mask = builder.scatter_image_features(
            core_model=core_model, input_ids=ids, inputs_embeds=embeddings, image_features=features
        )
        gradients = torch.autograd.grad(output, (embeddings, features), upstream)
        return output, mask, *gradients

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()

    for shift in (1, 2):
        ids.copy_(ids.roll(shift, dims=1))
        graph.replay()
        expected = run()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)
