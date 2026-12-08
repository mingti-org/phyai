from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.fft import dct

from enactive.modeling.components.fast_tokenizer import (
    create_action_tokenizer,
    load_action_tokenizer,
    resolve_bpe_asset_directory,
)


@pytest.fixture(params=["nvidia", "pi_fast"])
def action_tokenizer(request):
    return create_action_tokenizer(request.param, num_bins=17, action_dim=3, H_fut=4)


def _text_tokenizer(action_tokenizer):
    # Real text vocabularies may already contain a subset of action tokens.
    # Keep IDs noncontiguous and reverse their order to expose offset assumptions.
    mapping = {
        name: 11 + 3 * (len(action_tokenizer.special_token_names) - idx)
        for idx, name in enumerate(action_tokenizer.special_token_names)
    }
    return SimpleNamespace(unk_token_id=0, convert_tokens_to_ids=lambda name: mapping.get(name, 0)), mapping


def test_action_codes_use_actual_text_token_ids(action_tokenizer):
    text_tokenizer, mapping = _text_tokenizer(action_tokenizer)
    codes = [2, 0, action_tokenizer.num_vocab_tokens - 1, 2]

    token_ids = action_tokenizer.codes_to_token_ids(codes, text_tokenizer)

    assert token_ids == [mapping[action_tokenizer.special_token_names[code]] for code in codes]
    assert action_tokenizer.token_ids_to_codes(token_ids, text_tokenizer) == codes
    assert len(action_tokenizer.token_ids(text_tokenizer)) == action_tokenizer.num_vocab_tokens
    with pytest.raises(ValueError, match="outside the action vocabulary"):
        action_tokenizer.token_ids_to_codes(
            token_ids + [mapping[action_tokenizer.delimiter_names["fut_end"]]], text_tokenizer
        )


@pytest.mark.parametrize("invalid_id", [None, 0, -1, 2.5])
def test_action_vocabulary_rejects_unresolved_or_invalid_ids(action_tokenizer, invalid_id):
    text_tokenizer, mapping = _text_tokenizer(action_tokenizer)
    mapping[action_tokenizer.special_token_names[0]] = invalid_id
    with pytest.raises(ValueError, match="Action vocabulary"):
        action_tokenizer.token_ids(text_tokenizer)


def test_action_vocabulary_rejects_aliased_ids(action_tokenizer):
    text_tokenizer, mapping = _text_tokenizer(action_tokenizer)
    mapping[action_tokenizer.special_token_names[0]] = mapping[action_tokenizer.special_token_names[1]]
    with pytest.raises(ValueError, match="unique"):
        action_tokenizer.token_ids(text_tokenizer)


@pytest.mark.parametrize("invalid_code", [-1, 2048, 0.5])
def test_action_mapping_and_strict_decode_reject_invalid_codes(action_tokenizer, invalid_code):
    text_tokenizer, _ = _text_tokenizer(action_tokenizer)
    codes = action_tokenizer.encode_future(torch.zeros(4, 3))
    codes[0] = invalid_code
    with pytest.raises(ValueError, match="Action codes"):
        action_tokenizer.codes_to_token_ids(codes, text_tokenizer)
    with pytest.raises(ValueError, match="Action codes"):
        action_tokenizer.decode_strict(codes, T=4)


def test_strict_decode_rejects_incomplete_and_extra_chunks(action_tokenizer):
    codes = action_tokenizer.encode_future(torch.zeros(4, 3))
    for malformed in ([], codes[:-1], codes + codes):
        with pytest.raises(ValueError, match="expected"):
            action_tokenizer.decode_strict(malformed, T=4)


@pytest.mark.parametrize("asset", ["pi_native", "vln_h16_v1"])
@pytest.mark.parametrize("horizon,action_dim", [(4, 3), (16, 4), (50, 7)])
def test_fast_strict_decode_preserves_quantized_chunk_and_checkpoint(tmp_path, asset, horizon, action_dim):
    tokenizer = create_action_tokenizer(
        "pi_fast",
        bpe_dir=resolve_bpe_asset_directory(asset),
        action_dim=action_dim,
        H_fut=horizon,
    )
    actions = torch.linspace(-0.8, 0.8, horizon * action_dim).reshape(horizon, action_dim)
    codes = tokenizer.encode_future(actions)
    decoded = tokenizer.decode_strict(codes, T=horizon)

    assert decoded.shape == actions.shape
    # Orthonormal DCT preserves the coefficient rounding RMS bound of 0.5 / scale.
    assert (decoded - actions).square().mean().sqrt().item() <= 0.05 + 1e-6
    torch.testing.assert_close(decoded, tokenizer.decode(codes, T=horizon), rtol=0, atol=0)

    config_path = tmp_path / "action_tokenizer_config.json"
    tokenizer.save_config(str(config_path))
    restored = load_action_tokenizer(str(config_path))
    assert restored.encode_future(actions) == codes
    torch.testing.assert_close(restored.decode_strict(codes, T=horizon), decoded, rtol=0, atol=0)


def test_fast_legacy_decode_remains_tolerant():
    tokenizer = create_action_tokenizer("pi_fast", action_dim=3, H_fut=4)
    assert tokenizer.decode([], T=4).shape == (4, 3)
    with pytest.raises(ValueError, match="DCT coefficients"):
        tokenizer.decode_strict([], T=4)


def test_fast_unclipped_encoding_preserves_normalized_outliers_and_checkpoint(tmp_path):
    kwargs = dict(bpe_dir=resolve_bpe_asset_directory("pi_native"), action_dim=3, H_fut=4)
    tokenizer = create_action_tokenizer("pi_fast", clip_input=False, **kwargs)
    legacy = create_action_tokenizer("pi_fast", **kwargs)
    actions = torch.linspace(-2, 2, 12).reshape(4, 3)
    coefficients = np.rint(dct(actions.numpy(), axis=0, norm="ortho") * 10).astype(int)
    chars = "".join(chr(max(value + 354, 0)) for value in coefficients.flatten())
    expected = tokenizer._bpe_tokenizer(chars)["input_ids"]
    assert tokenizer.encode_future(actions) == expected
    assert legacy.encode_future(actions) == legacy.encode_future(actions.clamp(-1, 1))
    assert legacy.encode_future(actions) != expected
    decoded = tokenizer.decode_strict(expected, T=4)
    assert (decoded - actions).square().mean().sqrt().item() <= 0.05 + 1e-6

    config_path = tmp_path / "action_tokenizer_config.json"
    tokenizer.save_config(str(config_path))
    restored = load_action_tokenizer(str(config_path))
    assert restored.clip_input is False
    assert restored.encode_future(actions) == expected
    with pytest.raises(ValueError, match="finite normalized actions"):
        restored.encode_future(torch.full_like(actions, float("nan")))


def test_binning_strict_decode_preserves_quantization():
    tokenizer = create_action_tokenizer("nvidia", num_bins=17, action_dim=3, H_fut=4)
    actions = torch.linspace(-1, 1, 12).reshape(4, 3)
    decoded = tokenizer.decode_strict(tokenizer.encode_future(actions), T=4)
    assert decoded.shape == actions.shape
    assert (decoded - actions).abs().max().item() <= 1 / 16


@pytest.mark.parametrize("malformed", [torch.zeros(4, 2), torch.full((4, 3), float("nan"))])
def test_strict_decode_checks_returned_shape_and_finiteness(monkeypatch, malformed):
    tokenizer = create_action_tokenizer("nvidia", num_bins=17, action_dim=3, H_fut=4)
    monkeypatch.setattr(tokenizer, "decode", lambda codes, T: malformed)
    with pytest.raises(ValueError, match="Decoded actions must"):
        tokenizer.decode_strict([0] * 12, T=4)
