"""Exact DeepStack row-index updates against the original boolean read/write."""
from collections import Counter
from types import MethodType

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import BatchFeature

from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from enactive.modeling.ops.attention_spec import (
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)
from tools.ci.test_pimot_attention_preparation import _tiny_flow


def boolean_update(hidden, mask, embed):
    if mask is None or embed is None:
        return hidden
    result = hidden.clone()
    result[mask, :] = result[mask, :] + embed
    return result


class IndexOperations(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.nonzero.default:
            self.counts["nonzero"] += 1
        if func in (torch.ops.aten.index.Tensor, torch.ops.aten.index_put_.default,
                    torch.ops.aten.index_put.default, torch.ops.aten._index_put_impl_.default):
            if any(isinstance(index, torch.Tensor) and index.dtype == torch.bool for index in args[1]):
                self.counts["boolean_index"] += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("selection", ["mixed", "empty", "all", "noncontiguous"])
def test_update_preserves_values_gradients_empty_graph_and_adam(dtype, selection):
    rng = torch.Generator().manual_seed(63)
    source = torch.randn(2, 4, 5, dtype=dtype, generator=rng).transpose(1, 2)
    if selection != "noncontiguous":
        source = source.contiguous()
    mask = torch.tensor([[1, 0, 1, 0, 0], [0, 1, 0, 0, 1]], dtype=torch.bool)
    if selection == "empty":
        mask.zero_()
    elif selection == "all":
        mask.fill_(True)
    indices = torch.nonzero(mask.flatten(), as_tuple=False).flatten()
    embed = torch.randn(int(mask.sum()), 4, dtype=dtype, generator=rng)
    weights = torch.randn(source.shape, dtype=dtype, generator=rng)
    pairs = [(source.detach().clone().requires_grad_(), embed.detach().clone().requires_grad_()) for _ in range(2)]
    outputs = [boolean_update(pairs[0][0], mask, pairs[0][1]),
               LayerwiseFlowMatchingGenerator._apply_und_deepstack(None, pairs[1][0], indices, pairs[1][1])]
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    for output, (hidden, values) in zip(outputs, pairs):
        (output * weights).sum().backward()
        assert hidden.grad is not None and values.grad is not None
    for expected, actual in zip(pairs[0], pairs[1]):
        torch.testing.assert_close(expected.grad, actual.grad, rtol=0, atol=0)
    for parameters in pairs:
        torch.optim.AdamW(parameters, lr=0.01).step()
    for expected, actual in zip(pairs[0], pairs[1]):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


def test_absent_deepstack_preserves_input_identity():
    hidden = torch.ones(2, 3, 4, requires_grad=True)
    assert LayerwiseFlowMatchingGenerator._apply_und_deepstack(None, hidden, None, torch.ones(2, 4)) is hidden
    assert LayerwiseFlowMatchingGenerator._apply_und_deepstack(None, hidden, torch.tensor([1, 2]), None) is hidden


def _make_context(flow, rng, device, dtype, micro, layout):
    length = 9 if layout == "geometry" else 7
    hidden = torch.randn(2, length, 32, generator=rng, dtype=dtype).to(device).requires_grad_()
    pad = torch.ones(2, length, dtype=torch.bool)
    pad[0, -2:] = False
    pad[1, 0] = False
    mask = torch.zeros_like(pad)
    if layout != "empty":
        mask[0, [0, 2] if micro else [1, 3]] = True
        mask[1, [1, 4] if micro else [2]] = True
    count = int(mask.sum())
    embeds = [torch.randn(count, 32, generator=rng, dtype=dtype).to(device).requires_grad_() for _ in range(3)]
    visual = mask.clone()
    if layout == "geometry":
        # Final geometry-expanded context: broad visual slots include geometry,
        # while the dedicated DeepStack mask must keep excluding those slots.
        visual[:, 5:7] = True
    context = BatchFeature({
        "inputs_embeds": hidden, "und_pad_mask": pad.to(device),
        "position_ids": torch.arange(length, device=device).view(1, 1, -1).expand(3, 2, -1),
        "visual_pos_masks": visual.to(device), "deepstack_visual_pos_masks": mask.to(device),
        "deepstack_visual_embeds": embeds,
    })
    if layout == "cfg":
        context = flow._duplicate_und_context(context)
        mask = torch.cat([mask, mask])
    return context, mask, [hidden, *embeds]


def flow_deepstack_pair(device="cpu", dtype=torch.float32, mode="prefix_suffix", layout="mixed",
                        layer_call=True, recompute=False, insulate=False):
    """Real small Qwen/action-flow layers; GPU execution requires an explicit caller."""
    device = torch.device(device)
    results = []
    for legacy in (True, False):
        vlm, flow = _tiny_flow(dtype, "split_per_norm", layers=3)
        vlm.to(device)
        flow.to(device)
        flow._decoder().supports_fsdp_layer_forward = layer_call
        if recompute:
            if layer_call:
                vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                flow.generator_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                flow.gradient_checkpointing = True
                flow.gradient_checkpointing_kwargs = {"use_reentrant": False}
        rng = torch.Generator().manual_seed(67)
        all_inputs, values, losses, masks_by_id, indices_by_micro = [], [], [], {}, {}
        current = {"mask": None, "micro": None}
        native_apply = flow._apply_und_deepstack

        def apply(self, hidden, ds_indices, ds_embed, *, native_apply=native_apply,
                  masks_by_id=masks_by_id, indices_by_micro=indices_by_micro, current=current, legacy=legacy):
            if ds_indices is None or ds_embed is None:
                return native_apply(hidden, ds_indices, ds_embed)
            if id(ds_indices) not in masks_by_id:
                masks_by_id[id(ds_indices)] = current["mask"].to(device)
            expected_indices = torch.nonzero(masks_by_id[id(ds_indices)].cpu().flatten(), as_tuple=False).flatten()
            torch.testing.assert_close(ds_indices.cpu(), expected_indices, rtol=0, atol=0)
            if torch.is_grad_enabled():
                indices_by_micro.setdefault(current["micro"], []).append(ds_indices)
            if legacy:
                return boolean_update(hidden, masks_by_id[id(ds_indices)], ds_embed)
            return native_apply(hidden, ds_indices, ds_embed)

        flow._apply_und_deepstack = MethodType(apply, flow)
        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
        for micro in range(2):
            current["micro"] = micro
            context, expected_mask, inputs = _make_context(flow, rng, device, dtype, micro, layout)
            current["mask"] = expected_mask
            batch_size = context["inputs_embeds"].shape[0]
            tokens = torch.randn(batch_size, 3, 32, generator=rng, dtype=dtype).to(device).requires_grad_()
            condition = torch.randn(batch_size, 32, generator=rng, dtype=dtype).to(device).requires_grad_()
            gen_mask = torch.ones(batch_size, 3, dtype=torch.bool, device=device)
            gen_mask[0, -1] = False
            all_inputs.extend([*inputs, tokens, condition])
            gen_positions = flow._build_gen_position_ids(context, 3)
            if mode == "prefix_suffix":
                generated, hidden = flow._run_prefix_suffix(context, tokens, gen_mask, gen_positions, condition, return_und_hidden=True)
            else:
                cache, hidden, eligible = flow._encode_prefix(context, return_hidden=True, insulate_action_gradients=insulate)
                generated = flow._read_suffix(
                    context, cache, tokens, gen_mask, gen_positions, condition, fa2_unmasked_eligible=eligible)
                values.extend(tensor.detach().clone() for entry in cache for tensor in entry)
            for output in (generated, hidden):
                values.append(output.detach().clone())
                weights = torch.randn(output.shape, generator=rng).to(device)
                losses.append((output.float() * weights).sum())
            used = indices_by_micro[micro]
            assert len(used) == 3 and all(indices is used[0] for indices in used)
        assert len(masks_by_id) == 2  # Two outstanding forwards keep independent row plans.
        total = sum(losses)
        total.backward()
        named = [(f"{prefix}.{name}", parameter) for prefix, module in (("vlm", vlm), ("flow", flow))
                 for name, parameter in module.named_parameters()]
        gradients = {name: None if parameter.grad is None else parameter.grad.detach().clone() for name, parameter in named}
        gradients.update({f"input.{index}": None if tensor.grad is None else tensor.grad.detach().clone()
                          for index, tensor in enumerate(all_inputs)})
        # Keep empty visual inputs connected to the graph as zero-sized gradients.
        if layout == "empty":
            assert all(tensor.grad is not None for tensor in all_inputs if tensor.numel() == 0)
        torch.optim.AdamW([parameter for _, parameter in named], lr=1e-3).step()
        parameters = {name: parameter.detach().clone() for name, parameter in named}
        assert torch.equal(cpu_rng, torch.get_rng_state())
        if cuda_rng is not None:
            assert torch.equal(cuda_rng, torch.cuda.get_rng_state(device))
        results.append((values, total.detach().clone(), gradients, parameters))
    for expected, actual in zip(results[0][0], results[1][0]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
    for expected_mapping, actual_mapping in zip(results[0][2:], results[1][2:]):
        assert expected_mapping.keys() == actual_mapping.keys()
        for name, expected in expected_mapping.items():
            actual = actual_mapping[name]
            if expected is None:
                assert actual is None, name
            else:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=name)
    return {"device": str(device), "dtype": str(dtype), "mode": mode, "layout": layout,
            "layer_call": layer_call, "recompute": recompute, "insulate": insulate, "exact": True}


@pytest.mark.parametrize("dtype,mode,layout,layer_call,recompute,insulate", [
    (torch.float32, "prefix_suffix", "mixed", True, False, False),
    (torch.bfloat16, "prefix_suffix", "empty", False, True, False),
    (torch.float32, "cache", "geometry", True, True, False),
    (torch.bfloat16, "cache", "cfg", False, False, True),
])
def test_real_pi_paths_are_exact(dtype, mode, layout, layer_call, recompute, insulate):
    flow_deepstack_pair(dtype=dtype, mode=mode, layout=layout, layer_call=layer_call,
                        recompute=recompute, insulate=insulate)


@pytest.mark.parametrize("mode", ["prefix_suffix", "cache"])
@pytest.mark.parametrize("empty_list", [False, True])
def test_each_entry_prepares_one_index_and_layers_use_no_boolean_index(mode, empty_list):
    vlm, flow = _tiny_flow(torch.float32, "split_per_norm", layers=3)
    context, _, _ = _make_context(flow, torch.Generator().manual_seed(67), torch.device("cpu"), torch.float32, 0, "mixed")
    if empty_list:
        context["deepstack_visual_embeds"] = []
    operations = IndexOperations()
    with operations:
        if mode == "prefix_suffix":
            flow._run_prefix_suffix(context, torch.ones(2, 3, 32), torch.ones(2, 3, dtype=torch.bool),
                              flow._build_gen_position_ids(context, 3), torch.ones(2, 32))
        else:
            flow._encode_prefix(context, return_hidden=True)
    assert operations.counts["nonzero"] == (0 if empty_list else 1)
    assert operations.counts["boolean_index"] == 0


@pytest.mark.parametrize("training, expected_deepstack_layers", [(True, 2), (False, 3)], ids=["train", "eval"])
def test_cache_indices_follow_final_compacted_mask(monkeypatch, training, expected_deepstack_layers):
    from enactive.modeling.models.common import mot_attention
    from enactive.modeling.models.layerwise.action_flow import flow_matching_generator as module

    vlm, flow = _tiny_flow(torch.float32, "split_per_norm", layers=3)
    flow.train(training)
    flow.config.vlm_und_causal = False
    flow.config.operators["mot_attention"] = (
        ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2.to_dict()
    )
    context, _, _ = _make_context(flow, torch.Generator().manual_seed(67), torch.device("cpu"), torch.float32, 0, "mixed")
    context["inputs_embeds"] = context["inputs_embeds"][:1]
    context["und_pad_mask"] = torch.tensor([[True, False, True, True, False, True, True]])
    context["position_ids"] = context["position_ids"][:, :1]
    context["deepstack_visual_pos_masks"] = torch.tensor([[False, False, True, False, False, True, False]])
    context["deepstack_visual_embeds"] = [embed[:2] for embed in context["deepstack_visual_embeds"]]
    expected = torch.tensor([1, 3])
    original = flow._apply_und_deepstack
    observed = []

    def capture(hidden, ds_indices, ds_embed):
        observed.append(ds_indices)
        assert hidden.shape == (1, 5, 32)
        torch.testing.assert_close(ds_indices, expected, rtol=0, atol=0)
        return original(hidden, ds_indices, ds_embed)

    def cpu_attention(*args, **kwargs):
        # Exercise the real compaction/control path without invoking a CUDA-only kernel.
        kwargs["mot_attention"] = ATTENTION_SCALED_DOT_PRODUCT_SDPA
        return mot_attention.mot_attention_bhsd(*args, **kwargs)

    monkeypatch.setattr(flow, "_apply_und_deepstack", capture)
    monkeypatch.setattr(module, "mot_attention_bhsd", cpu_attention)
    cache, hidden, eligible = flow._encode_prefix(context, return_hidden=False)
    assert hidden is None and eligible
    assert len(cache) == 3 and all(entry is not None for entry in cache)
    assert len(observed) == expected_deepstack_layers and all(indices is observed[0] for indices in observed)
