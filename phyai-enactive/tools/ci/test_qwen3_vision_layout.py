"""Bounded vision equivalence against HF and the frozen temporal executor.

CPU tests use real Qwen modules, including trainable positions and temporal
attention. The same assertions can exercise CUDA/FA2 inside an allocated Run.
"""
import copy
from types import MethodType
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionConfig, Qwen3VLVisionModel

from enactive.modeling.components.visual_memory.temporal_vit import ensure_temporal_modules
from enactive.modeling.components.vlm.qwen3_vl import Qwen3VLVisualMemoryHost
from enactive.modeling.components.vlm.qwen3_vision import (
    VisionLayout, prepare_qwen3_vision, vision_attention_forward, vision_forward,
)
from tools.ci.fixtures.qwen3_temporal_reference import reference_temporal_forward
from tools.ci.fixtures.qwen3_front_reference import reference_mix_current_front


def make_pair(dtype=torch.float32, backend="sdpa", device="cpu", mode="joint_causal_replace", checkpoint=False,
              vision_dimensions=None):
    torch.manual_seed(231)
    dimensions = dict(
        depth=4, hidden_size=32, out_hidden_size=32, intermediate_size=64,
        num_heads=4, patch_size=2, temporal_patch_size=2, spatial_merge_size=2,
        num_position_embeddings=16, deepstack_visual_indexes=[0, 3],
    )
    dimensions.update(vision_dimensions or {})
    config = Qwen3VLVisionConfig(**dimensions)
    # Construct on CPU without FA2 availability checks; choose the actual
    # attention executor only after moving this tiny fixture to its device.
    config._attn_implementation = "sdpa"
    reference = Qwen3VLVisionModel(config)
    host = Qwen3VLVisualMemoryHost(dict(
        type="video_vit", temporal_attention_every=4, temporal_causal=True,
        temporal_attn_mode=mode, output_mode="current_only",
        cross_frame_bias_start=-2.0, cross_frame_bias_hold_steps=0, cross_frame_bias_warmup_steps=30,
    ))
    for index, block in enumerate(reference.blocks):
        if host.temporal_config.uses_temporal_attention(index):
            ensure_temporal_modules(block, ops=host.temporal_ops, config=host.temporal_config)
    reference.to(device=device, dtype=dtype).train()
    reference.config._attn_implementation = backend
    if checkpoint:
        reference.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimized = copy.deepcopy(reference)
    state = torch.random.get_rng_state().clone()
    parameter_ids = [id(p) for p in optimized.parameters()]
    keys = tuple(optimized.state_dict())
    prepare_qwen3_vision(optimized)
    assert parameter_ids == [id(p) for p in optimized.parameters()]
    assert keys == tuple(optimized.state_dict())
    assert torch.equal(state, torch.random.get_rng_state())
    assert "forward" not in reference.__dict__
    return reference, optimized, host


def run_backward(model, host, grid, pixels, *, temporal, reference=False):
    pixels = pixels.detach().clone().requires_grad_(True)
    grid_rows = grid.cpu().tolist()
    frames = max(row[0] for row in grid_rows)
    pose = torch.arange(len(grid_rows) * frames * 4, device=pixels.device, dtype=torch.float32)
    pose = (pose.reshape(len(grid_rows), frames, 4) / 100).to(pixels.dtype).requires_grad_(True)
    gaps = torch.arange(frames - 1, -1, -1, device=pixels.device).float().expand(len(grid_rows), -1)
    masks = []
    native_sdpa = F.scaled_dot_product_attention
    def observe_mask(*args, **kwargs):
        mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
        if mask is not None:
            masks.append(mask.detach().clone())
        return native_sdpa(*args, **kwargs)
    with patch.object(F, "scaled_dot_product_attention", observe_mask):
        if temporal:
            fn = reference_temporal_forward if reference else type(host)._forward_visual_with_temporal
            output, deepstack = fn(host, model, pixels, grid, pose_delta=pose, frame_gaps=gaps, global_step=19)
        else:
            output, deepstack = model(pixels, grid_thw=grid)
        loss = output.float().square().mean() + sum(x.float().square().mean() for x in deepstack)
        loss.backward()
    grads = {name: p.grad.detach().clone() if p.grad is not None else None for name, p in model.named_parameters()}
    grads["input.pixels"] = pixels.grad
    grads["input.pose"] = pose.grad
    return (output.detach(), [x.detach() for x in deepstack]), grads, masks


def assert_results_equal(actual, expected, *, rtol=0, atol=0):
    torch.testing.assert_close(actual[0], expected[0], rtol=rtol, atol=atol)
    assert actual[1].keys() == expected[1].keys()
    for name, grad in expected[1].items():
        if grad is None:
            assert actual[1][name] is None, name
        else:
            torch.testing.assert_close(actual[1][name], grad, rtol=rtol, atol=atol, msg=name)
    assert len(actual[2]) == len(expected[2])
    for actual_mask, expected_mask in zip(actual[2], expected[2], strict=True):
        torch.testing.assert_close(actual_mask, expected_mask, rtol=0, atol=0)


@pytest.mark.parametrize("grid", [[[1, 2, 2]], [[2, 4, 6], [1, 2, 4], [3, 6, 2]]])
def test_layout_preserves_boundaries_and_integer_lengths(grid):
    grid = torch.tensor(grid)
    layout = VisionLayout.prepare(grid, "cpu")
    lengths = torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0])
    expected = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0), value=0)
    assert torch.equal(layout.cu_seqlens, expected)
    assert layout.cu_seqlens.dtype == torch.int32
    assert layout.lengths == tuple(lengths.tolist())
    assert type(layout.max_seqlen) is int and layout.max_seqlen == lengths.max().item()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_native_vision_outputs_deepstack_and_all_gradients(dtype, backend):
    reference, optimized, host = make_pair(dtype, backend)
    grid = torch.tensor([[2, 4, 6], [1, 2, 4]])
    pixels = torch.randn(int(grid.prod(-1).sum()), 24).to(dtype)
    expected = run_backward(reference, host, grid, pixels, temporal=False)
    actual = run_backward(optimized, host, grid, pixels, temporal=False)
    assert_results_equal(actual, expected)
    assert actual[1]["pos_embed.weight"].count_nonzero() > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode,checkpoint", [
    ("joint_causal_replace", False), ("joint_causal_replace", True),
    ("joint_causal", False), ("same_patch", False),
])
def test_temporal_output_gradient_mask_and_single_frame_in_mixed_batch(dtype, mode, checkpoint):
    reference, optimized, host = make_pair(dtype, mode=mode, checkpoint=checkpoint)
    grid = torch.tensor([[3, 4, 4], [1, 2, 4]])
    pixels = torch.randn(int(grid.prod(-1).sum()), 24).to(dtype)
    expected = run_backward(reference, host, grid, pixels, temporal=True, reference=True)
    actual = run_backward(optimized, host, grid, pixels, temporal=True)
    assert_results_equal(actual, expected)
    assert any(g is not None and bool(g.count_nonzero()) for k, g in actual[1].items() if "temporal_attn" in k)


def test_future_frame_cannot_change_earlier_outputs_or_gradients():
    _, visual, host = make_pair()
    grid = torch.tensor([[3, 4, 4]])
    pixels = torch.randn(48, 24).requires_grad_(True)
    original, deepstack = host._forward_visual_with_temporal(visual, pixels, grid, global_step=19)
    changed = pixels.detach().clone()
    changed[32:] += 3
    perturbed, perturbed_deepstack = host._forward_visual_with_temporal(visual, changed, grid, global_step=19)
    torch.testing.assert_close(original[:8], perturbed[:8], rtol=0, atol=0)
    for a, b in zip(deepstack, perturbed_deepstack, strict=True):
        torch.testing.assert_close(a[:8], b[:8], rtol=0, atol=0)
    original[:8].square().sum().backward()
    assert pixels.grad[32:].count_nonzero() == 0
    assert pixels.grad[:32].count_nonzero() > 0


def test_learned_position_values_are_recomputed_on_every_call():
    reference, optimized, _ = make_pair()
    grid, pixels = torch.tensor([[1, 4, 4]]), torch.randn(16, 24)
    first = optimized(pixels, grid)[0].detach()
    with torch.no_grad():
        delta = torch.randn_like(reference.pos_embed.weight) * .1
        reference.pos_embed.weight.add_(delta)
        optimized.pos_embed.weight.add_(delta)
    second = optimized(pixels, grid)[0]
    torch.testing.assert_close(second, reference(pixels, grid)[0], rtol=0, atol=0)
    assert not torch.equal(first, second)


@pytest.mark.parametrize("hook_before_prepare", [False, True])
@pytest.mark.parametrize("no_grad", [False, True])
def test_prepared_vision_preserves_accelerate_hooks_and_detach(hook_before_prepare, no_grad):
    from accelerate.hooks import ModelHook, add_hook_to_module, remove_hook_from_module

    class ScaleInputHook(ModelHook):
        def __init__(self):
            self.no_grad = no_grad
            self.pre_calls = self.post_calls = 0

        def pre_forward(self, module, *args, **kwargs):
            self.pre_calls += 1
            return (args[0] * 0.75, *args[1:]), kwargs

        def post_forward(self, module, output):
            self.post_calls += 1
            return output

    reference, _, host = make_pair()
    optimized = copy.deepcopy(reference)
    identities = [id(p) for p in optimized.parameters()]
    keys = tuple(optimized.state_dict())
    torch_hook_calls = []
    handle = optimized.register_forward_pre_hook(lambda *args: torch_hook_calls.append(True))
    reference_hooks, optimized_hooks = [], []
    for module in (reference, reference.blocks[0].attn):
        hook = ScaleInputHook()
        add_hook_to_module(module, hook)
        reference_hooks.append(hook)
    if not hook_before_prepare:
        prepare_qwen3_vision(optimized)
    for module in (optimized, optimized.blocks[0].attn):
        hook = ScaleInputHook()
        add_hook_to_module(module, hook)
        optimized_hooks.append(hook)
    prepare_qwen3_vision(optimized)
    wrapped_forwards = (optimized.forward, optimized.blocks[0].attn.forward)
    prepare_qwen3_vision(optimized)
    assert wrapped_forwards == (optimized.forward, optimized.blocks[0].attn.forward)
    assert identities == [id(p) for p in optimized.parameters()]
    assert keys == tuple(optimized.state_dict())

    grid, pixels = torch.tensor([[2, 4, 4], [1, 2, 4]]), torch.randn(40, 24)
    if no_grad:
        expected, actual = reference(pixels, grid), optimized(pixels, grid)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not actual[0].requires_grad
    else:
        expected = run_backward(reference, host, grid, pixels, temporal=False)
        actual = run_backward(optimized, host, grid, pixels, temporal=False)
        assert_results_equal(actual, expected)
    assert all((hook.pre_calls, hook.post_calls) == (1, 1)
               for hook in reference_hooks + optimized_hooks)
    assert len(torch_hook_calls) == 1

    remove_hook_from_module(reference, recurse=True)
    remove_hook_from_module(optimized, recurse=True)
    assert optimized.forward.__func__ is vision_forward
    assert optimized.blocks[0].attn.forward.__func__ is vision_attention_forward
    torch.testing.assert_close(optimized(pixels, grid), reference(pixels, grid), rtol=0, atol=0)
    assert len(torch_hook_calls) == 2
    assert all((hook.pre_calls, hook.post_calls) == (1, 1) for hook in optimized_hooks)
    handle.remove()


@pytest.mark.parametrize("frames", [1, 16])
def test_single_frame_and_full_history_preserve_temporal_semantics(frames):
    reference, optimized, host = make_pair(torch.bfloat16)
    grid = torch.tensor([[frames, 2, 2]])
    pixels = torch.randn(frames * 4, 24).bfloat16()
    # A single frame retains every native spatial block. The historical temporal
    # executor skipped replacement blocks entirely when no history was present.
    expected = run_backward(reference, host, grid, pixels, temporal=frames > 1, reference=frames > 1)
    actual = run_backward(optimized, host, grid, pixels, temporal=True)
    assert_results_equal(actual, expected)
    if frames == 1:
        assert actual[1]["input.pose"] is None
        assert all(gradient is None for name, gradient in actual[1].items() if "temporal_" in name)


class VisionOwner(torch.nn.Module):
    """HF's image split contract around a real tiny vision tower."""
    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    def get_image_features(self, pixels, grid):
        output, deepstack = self.visual(pixels, grid_thw=grid)
        sizes = (grid.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        return torch.split(output, sizes), deepstack


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_multiview_current_frame_replacement_and_deepstack_gradients(dtype):
    reference, optimized, host = make_pair(dtype)
    old_host = copy.copy(host)
    old_host._get_visual_module = lambda model: model.visual
    old_host._forward_visual_with_temporal = MethodType(reference_temporal_forward, old_host)
    old_host._mix_current_front_with_native_views = MethodType(reference_mix_current_front, old_host)
    # Two samples with different view counts; memory is ordered sample1, sample0.
    image_grid = torch.tensor([[1, 4, 4]] * 6)
    memory_grid = torch.tensor([[3, 4, 4], [2, 4, 4]])
    images, memory = torch.randn(96, 24).to(dtype), torch.randn(80, 24).to(dtype)
    counts, indices = torch.tensor([4, 2]), torch.tensor([1, 0])
    results = []
    for visual, executor in ((reference, old_host), (optimized, host)):
        image_input = images.clone().requires_grad_(True)
        memory_input = memory.clone().requires_grad_(True)
        owner = VisionOwner(visual)
        with patch.object(owner, "get_image_features", wraps=owner.get_image_features) as native:
            output, deepstack = executor.video_vit_image_features(
                owner, image_input, image_grid, output_mode="current_only",
                memory_pixels=memory_input, memory_grid=memory_grid,
                image_counts_per_sample=counts, sample_indices=indices, global_step=19,
            )
        # Retain full native encoding before replacing the front views.
        native.assert_called_once()
        assert native.call_args.args[0].shape[0] == 96
        assert native.call_args.args[1].shape[0] == 6
        assert [len(x) for x in output] == [4] * 6
        loss = sum(x.float().square().sum() for x in [*output, *deepstack])
        loss.backward()
        results.append((([x.detach() for x in output], [x.detach() for x in deepstack]),
                        {**{n: p.grad for n, p in visual.named_parameters()},
                         "images": image_input.grad, "memory": memory_input.grad}, []))
        # Current-front inputs are replaced (sample0 view0 and sample1 view0);
        # side-view pixels retain their contribution and gradients.
        assert image_input.grad[:16].count_nonzero() == 0
        assert image_input.grad[64:80].count_nonzero() == 0
        assert image_input.grad[16:64].count_nonzero() > 0
        assert memory_input.grad.count_nonzero() > 0
    assert_results_equal(results[1], results[0])
