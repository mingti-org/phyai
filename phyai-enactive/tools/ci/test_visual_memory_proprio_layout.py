"""Reject retired proprio layouts while preserving temporal position modes."""

import json

import pytest

from enactive.core.config.visual_memory import normalize_visual_memory_config


@pytest.mark.parametrize("mode", ["none", "disabled", "fixed_sinusoidal_zero_current", "fixed_sinusoidal_slot_zero_current"])
def test_temporal_position_mode_survives_normalization(mode):
    config = {"type": "video_vit", "temporal_pos_embed": mode}
    assert normalize_visual_memory_config(json.loads(json.dumps(config))) == config


@pytest.mark.parametrize("mode", [None, True, "slots", "", 1])
def test_temporal_position_mode_rejects_unknown_value(mode):
    with pytest.raises(ValueError, match="temporal_pos_embed"):
        normalize_visual_memory_config({"type": "video_vit", "temporal_pos_embed": mode})


@pytest.mark.parametrize("layout", [None, "suffix", {"version": 1, "placement": "prefix"}, {"version": 1, "placement": "suffix"}, {}, {"placement": "suffix"},
    {"version": 1}, {"version": 0, "placement": "suffix"},
    {"version": 2, "placement": "suffix"}, {"version": True, "placement": "suffix"},
    {"version": 1.0, "placement": "suffix"}, {"version": 1, "placement": "middle"},
    {"version": 1, "placement": []}, {"version": 1, "placement": "suffix", "other": 1}])
def test_explicit_proprio_layout_rejects_ambiguous_contract(layout):
    with pytest.raises(ValueError, match="proprio_token_layout"):
        normalize_visual_memory_config({"type": "video_vit", "proprio_token_layout": layout})
