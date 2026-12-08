"""Mask constants share storage; sample-dependent attention remains independent."""
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from enactive.modeling.components.visual_memory import temporal_vit as temporal
from tools.ci.test_qwen3_vision_layout import make_pair, run_backward, assert_results_equal


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias,causal,checkpoint", [(0., True, False), (-2., True, True), (1., False, False)])
def test_mask_reuse_preserves_values_gradients_rng_and_checkpoint(dtype, bias, causal, checkpoint):
    reference, optimized, host = make_pair(dtype, checkpoint=checkpoint,
                                           vision_dimensions={"depth": 8, "deepstack_visual_indexes": [0, 7]})
    host.temporal_config = replace(host.temporal_config, cross_frame_bias_start=bias, temporal_causal=causal)
    grid = torch.tensor([[3, 4, 4], [3, 2, 8], [2, 2, 4], [1, 4, 4]])
    pixels = torch.randn(int(grid.prod(-1).sum()), 24).to(dtype)
    state = torch.get_rng_state().clone()
    with patch.object(temporal, "build_block_causal_additive_mask", wraps=temporal.build_block_causal_additive_mask) as build:
        expected = run_backward(reference, host, grid, pixels, temporal=True, reference=True)
        old_count = build.call_count
    with patch.object(temporal, "build_block_causal_additive_mask", wraps=temporal.build_block_causal_additive_mask) as build:
        actual = run_backward(optimized, host, grid, pixels, temporal=True)
        # Two temporal layouts plus the still image's native spatial mask.
        assert build.call_count == 3
    assert old_count == (16 if checkpoint else 8)
    assert_results_equal(actual, expected)
    assert torch.equal(state, torch.get_rng_state())
    # A changed curriculum step creates a new forward-local mask, with no stale reuse.
    with patch.object(temporal, "build_block_causal_additive_mask", wraps=temporal.build_block_causal_additive_mask) as build:
        host._forward_visual_with_temporal(optimized, pixels, grid, global_step=30)
        assert build.call_count == 3
        assert all(call.kwargs["cross_frame_bias"] == 0. for call in build.call_args_list)
