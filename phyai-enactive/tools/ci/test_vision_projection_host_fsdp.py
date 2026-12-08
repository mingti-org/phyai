"""Actual image-feature host retains compute dtype with flattened QKV ownership."""

from copy import deepcopy
from datetime import timedelta
import os

import pytest
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from enactive.modeling.components.vlm.attention_config import vision_attention_execution_key
from enactive.modeling.components.vlm.paligemma import PaliGemmaVisualMemoryHost
from enactive.modeling.components.vlm.vision_projection import configure_siglip_qkv_projection
from enactive.modeling.ops.arithmetic_spec import VISION_SCALING_SCALAR_MULTIPLY_EAGER
from enactive.modeling.ops.attention_spec import (
    VISION_ATTENTION_PACKED_QKV,
    VISION_ATTENTION_PROVIDER_EAGER,
)
from tools.ci.test_pi_mixed_precision_contract import tiny_joint_model


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "implementation,selection",
    [
        ("separate", VISION_ATTENTION_PROVIDER_EAGER),
        ("packed", VISION_ATTENTION_PROVIDER_EAGER),
        ("packed", VISION_ATTENTION_PACKED_QKV),
    ],
)
def test_actual_image_host_with_flattened_projection_owner(tmp_path, device_name, implementation, selection):
    if device_name == "cuda" and (os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1" or not torch.cuda.is_available()):
        pytest.skip("Explicit opt-in and CUDA required")
    assert not dist.is_initialized()
    device = torch.device(device_name)
    dist.init_process_group(
        "gloo" if device_name == "cpu" else "nccl",
        init_method=f"file://{tmp_path / 'rendezvous'}",
        rank=0,
        world_size=1,
        timeout=timedelta(minutes=2),
    )
    try:
        reference = tiny_joint_model(mixed=True, layers=1).to(device)
        for model in (reference,):
            model.config.apply_vision_qkv_layout_override(implementation)
            execution_key = vision_attention_execution_key(selection)
            model.config.operators["vision_attention"] = selection.to_dict()
            model.config.operators["vision_attention_scaling"] = (
                VISION_SCALING_SCALAR_MULTIPLY_EAGER.to_dict()
            )
            model.config.vlm_config["attn_implementation"] = {
                "text_config": "eager",
                "vision_config": execution_key,
            }
            vision_config = model.understander.model.vision_tower.vision_model.config
            vision_config._attn_implementation = execution_key
            model._configure_pi_model_numerics()
            configure_siglip_qkv_projection(model.understander.model.vision_tower, implementation=implementation)
        candidate = deepcopy(reference)
        vision = candidate.understander.model.vision_tower.vision_model
        attention = vision.encoder.layers[0].self_attn
        wrappers = []
        if implementation == "packed":
            owner = FSDP(attention, device_id=device, use_orig_params=False)
            vision.encoder.layers[0].self_attn = owner
            wrappers.append(owner)
            assert not list(attention.q_proj.parameters())
            assert not list(attention.k_proj.parameters())
            assert not list(attention.v_proj.parameters())
            assert next(owner.parameters()).dtype == torch.bfloat16
        else:
            for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                owner = FSDP(getattr(attention, name), device_id=device, use_orig_params=False)
                setattr(attention, name, owner)
                wrappers.append(owner)
            assert next(attention.q_proj.parameters()).dtype == torch.bfloat16
        observed_dtypes = []
        vision.encoder.register_forward_pre_hook(
            lambda _module, _args, kwargs: observed_dtypes.append(kwargs["inputs_embeds"].dtype),
            with_kwargs=True,
        )
        host = PaliGemmaVisualMemoryHost({"type": "native", "image_batch_size": 1})
        pixels = torch.rand(3, 3, 8, 8, device=device, dtype=torch.float32) * 2 - 1
        expected, _ = host.native_image_features(reference.understander, pixels)
        actual, _ = host.native_image_features(candidate.understander, pixels)
        assert observed_dtypes == [torch.bfloat16] * 3
        assert vision.embeddings.patch_embedding.weight.dtype == torch.float32
        assert vision.embeddings.position_embedding.weight.dtype == torch.float32
        assert len(actual) == len(expected) == 3
        for left, right in zip(actual, expected, strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        cotangents = [torch.randn_like(value) for value in expected]
        for features in (actual, expected):
            torch.autograd.backward(features, cotangents)
        for wrapper in wrappers:
            assert all(
                parameter.grad is not None and parameter.grad.isfinite().all() and parameter.grad.count_nonzero()
                for parameter in wrapper.parameters()
            )
        parameters = list(candidate.understander.model.vision_tower.named_parameters())
        for name, parameter in parameters:
            if "_fsdp_wrapped_module" not in name:
                other = reference.understander.model.vision_tower.get_parameter(name)
                assert (parameter.grad is None) == (other.grad is None), name
                if parameter.grad is not None:
                    torch.testing.assert_close(parameter.grad, other.grad, rtol=0, atol=0, msg=name)
    finally:
        dist.destroy_process_group()
