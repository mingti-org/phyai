"""Matched selective precision through real flat-parameter FSDP ownership.

Run two CUDA ranks with torchrun. The CPU case checks the same model/metadata
oracle on one Gloo rank; it does not claim FULL_SHARD or CUDA coverage.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import timedelta
from functools import partial
import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

from enactive.modeling.components.vlm.vision_projection import PackedSiglipAttention
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.ops.arithmetic_spec import RMS_NORM_FP32_EAGER
from enactive.training.rl.policies.sft_matched import EnactiveSFTPolicy, _apply_precision, _matched_fsdp_mapping_output
from tools.ci.test_joint_training_attention import _to_device
from tools.ci.test_joint_training_attention_fsdp import fsdp_process_group as _fsdp_process_group
from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model


fsdp_process_group = _fsdp_process_group


class _PreparedSFTPolicy(EnactiveSFTPolicy):
    """Same matched owner/dict boundary, with canonical inputs already built.

    This test isolates FSDP execution; it does not replace the production raw
    observation adapter or require the external RLinf ForwardType enum.
    """

    def forward(self, **batch):
        return dict(self.model(**batch))


def _model(checkpointing):
    template = tiny_joint_model(mixed=True)
    config = deepcopy(template.config)
    config.operators["rms_norm"] = RMS_NORM_FP32_EAGER.to_dict()
    config.apply_training_attention_override("joint")
    config.apply_vision_qkv_layout_override("packed")
    model = LayerwiseModel(config).float()
    inventory = {
        name: {"shape": list(value.shape), "dtype": str(value.dtype)}
        for name, value in template.state_dict().items()
        if value.is_floating_point()
    }
    _apply_precision(model, inventory)
    model.load_state_dict(template.state_dict(), strict=True)
    model.set_knowledge_insulation(False)
    model.configure_training(ModelTrainingPolicy(tune_understander=True, tune_generator=True, tune_bridge=False))
    model.configure_representation_training(enabled=True)
    flow = model.generator.flow_model
    flow.gradient_checkpointing = checkpointing
    flow.gradient_checkpointing_kwargs = {"use_reentrant": False}
    # Nonzero gates/action head exercise both backbones on the first update.
    torch.manual_seed(198)
    torch.nn.init.normal_(flow.action_out_proj.weight, std=0.1)
    for projections in (flow.adarms_input_proj, flow.adarms_post_proj):
        for projection in projections:
            torch.nn.init.normal_(projection.weight, std=0.02)
    return model.train()


def _clean_name(name):
    return name.replace("_fsdp_wrapped_module.", "").removesuffix("._fsdp_wrapped_module")


def _flat_slices(wrapped, reference):
    """Yield actual local parameter ranges, excluding FSDP shard padding.

    FlatParameter metadata is deliberately inspected in this PyTorch CI probe;
    production code does not depend on these private attributes.
    """
    for owner_name, owner in wrapped.named_modules():
        if not isinstance(owner, FSDP) or owner._handle is None:
            continue
        flat = owner._handle.flat_param
        prefix = _clean_name(owner_name)
        for fqn, numel, info in zip(flat._fqns, flat._numels, flat._shard_param_infos, strict=True):
            name = ".".join(filter(None, (prefix, _clean_name(fqn))))
            parameter = reference.get_parameter(name)
            assert numel == parameter.numel(), name
            assert flat.dtype == parameter.dtype, name
            if info.in_shard:
                local = slice(info.offset_in_shard, info.offset_in_shard + info.numel_in_shard)
                original = slice(info.intra_param_start_idx, info.intra_param_end_idx + 1)
                assert original.stop - original.start == local.stop - local.start
                yield name, flat, local, parameter, original


def _average_reference_gradients(reference, wrapped, world_size):
    """Match default FSDP reduction arithmetic in each storage dtype.

    param/reduce/buffer_dtype are all None, as in matched Stage-1. No FP32
    gradient cast is introduced. At two ranks, all-reduce and reduce-scatter
    sum the same two operands; pre/post division follows the actual FSDP state.
    """
    if world_size == 1:
        return
    parameters = list(reference.parameters())
    present = torch.tensor([p.grad is not None for p in parameters], device=parameters[0].device, dtype=torch.int32)
    dist.all_reduce(present)
    pre, post = wrapped._gradient_predivide_factor, wrapped._gradient_postdivide_factor
    for parameter, count in zip(parameters, present.tolist(), strict=True):
        if count == 0:
            continue
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        assert parameter.grad.dtype == parameter.dtype
        if pre != 1:
            parameter.grad.div_(pre)
        dist.all_reduce(parameter.grad)
        if post != 1:
            parameter.grad.div_(post)


def _compare_shards(wrapped, reference, *, gradients):
    elements = nonzero = 0
    for name, flat, local, parameter, original in _flat_slices(wrapped, reference):
        actual = flat.grad if gradients else flat
        expected = parameter.grad if gradients else parameter
        # A flat owner can contain an unused parameter alongside a used one.
        if expected is None:
            assert actual is None or not actual[local].count_nonzero(), name
        else:
            assert actual is not None, name
            actual_part, expected_part = actual[local], expected.reshape(-1)[original]
            assert actual_part.isfinite().all(), name
            torch.testing.assert_close(actual_part, expected_part, rtol=0, atol=0, msg=name)
            nonzero += int(actual_part.count_nonzero())
        elements += local.stop - local.start
    total = torch.tensor(elements, device=next(reference.parameters()).device, dtype=torch.int64)
    dist.all_reduce(total)
    expected_total = sum(p.numel() for p in reference.parameters())
    assert int(total) == expected_total, (
        f"Flat FSDP owns {int(total)} elements; reference owns {expected_total} unique elements. "
        "Check shared parameters across independently wrapped owners."
    )
    return {"local_elements": elements, "global_elements": int(total), "nonzero_local_elements": nonzero}


def _run_case(device, world_size, rank, checkpointing, checkpoint_root=None):
    report = {
        "passed": False,
        "rank": rank,
        "world_size": world_size,
        "device": str(device),
        "checkpointing": checkpointing,
        "use_orig_params": False,
        "rtol": 0,
        "atol": 0,
        "parameter_precision": "selective BF16/FP32",
        "mixed_precision": {"param_dtype": None, "reduce_dtype": None, "buffer_dtype": None},
        "operators": {"rms_norm": RMS_NORM_FP32_EAGER.to_dict()},
        "training_attention_execution": "joint",
        "vision_qkv_layout": "packed",
        "steps": [],
    }
    try:
        reference_model = _model(checkpointing).to(device)
        candidate_model = deepcopy(reference_model)
        reference = _PreparedSFTPolicy(reference_model)
        candidate = _PreparedSFTPolicy(candidate_model)
        aliases = {}
        for name, parameter in reference.named_parameters(remove_duplicate=False):
            aliases.setdefault(id(parameter), []).append(name)
        report["prewrap_shared_parameter_groups"] = [names for names in aliases.values() if len(names) > 1]
        # Reuse the real matched adapter's ownership labels, without duplicating
        # its input pipeline or importing the external RLinf runtime in tests.
        policy = partial(
            lambda_auto_wrap_policy,
            lambda_fn=lambda module: getattr(module, "_fsdp_wrap_name", None) == "matched_precision_leaf",
        )
        wrapped = FSDP(
            candidate,
            device_id=device,
            use_orig_params=False,
            sync_module_states=device.type == "cuda",
            auto_wrap_policy=policy,
            mixed_precision=MixedPrecision(param_dtype=None, reduce_dtype=None, buffer_dtype=None),
            sharding_strategy=ShardingStrategy.FULL_SHARD,
        )
        owners = [module for module in wrapped.modules() if isinstance(module, FSDP)]
        packed_owners = [module for module in owners if isinstance(module.module, PackedSiglipAttention)]
        assert len(packed_owners) == 2
        for owner in packed_owners:
            assert not isinstance(owner.module.q_proj, FSDP)
            assert not list(owner.module.q_proj.parameters())
        mha_owners = [module for module in owners if isinstance(module.module, torch.nn.MultiheadAttention)]
        assert len(mha_owners) == sum(isinstance(module, torch.nn.MultiheadAttention) for module in reference.modules())
        assert mha_owners
        assert all(not isinstance(owner.module.out_proj, FSDP) for owner in mha_owners)
        assert isinstance(candidate.model.generator.flow_model, FSDP)
        assert not isinstance(candidate.model.generator.flow_model.module.action_in_proj, FSDP)
        assert not isinstance(candidate.model.generator.flow_model.module.action_out_proj, FSDP)
        assert all(not owner._use_orig_params for owner in owners)
        if world_size > 1:
            assert all(owner.sharding_strategy == ShardingStrategy.FULL_SHARD for owner in owners)
        report["actual_sharding_strategy"] = str(wrapped.sharding_strategy)
        report["fsdp_owners"] = len(owners)
        report["packed_attention_owners"] = len(packed_owners)
        report["initial_parameters"] = _compare_shards(wrapped, reference, gradients=False)
        torch.manual_seed(381 + rank)
        batch = joint_batch()
        batch["action_input"]["action"].add_(rank * 0.03)
        batch["noise"].add_(rank * 0.1)
        digest = hashlib.sha256(batch["pixel_values"].numpy().tobytes()).hexdigest()
        digests = [None] * world_size
        dist.all_gather_object(digests, digest)
        assert len(set(digests)) == world_size
        report["rank_batch_sha256"] = digests
        batch = _to_device(batch, device)
        optimizers = [
            torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0, foreach=False)
            for model in (reference, wrapped)
        ]
        shared_flat = wrapped._handle.flat_param
        assert len(shared_flat._shared_param_infos) == 1
        assert sum(shared_flat._numels) == reference.model.understander.lm_head.weight.numel()
        assert (
            sum(parameter is shared_flat for group in optimizers[1].param_groups for parameter in group["params"]) == 1
        )
        tracked = reference.model.generator.flow_model.action_out_proj.weight
        for step in range(2):
            before = tracked.detach().clone()
            expected = reference(**batch)
            actual = wrapped(**batch)
            for key in ("loss", "loss_action", "loss_representation"):
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0, msg=key)
            expected["loss"].backward()
            actual["loss"].backward()
            report["reduction_divisors"] = {
                "pre": wrapped._gradient_predivide_factor,
                "post": wrapped._gradient_postdivide_factor,
            }
            _average_reference_gradients(reference, wrapped, world_size)
            gradients = _compare_shards(wrapped, reference, gradients=True)
            assert gradients["nonzero_local_elements"] > 0
            for layer in reference.model.understander.model.vision_tower.vision_model.encoder.layers:
                for projection in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                    assert projection.weight.grad is not None and projection.weight.grad.count_nonzero()
            for optimizer in optimizers:
                optimizer.step()
            parameters = _compare_shards(wrapped, reference, gradients=False)
            assert not torch.equal(before, tracked), "The real action head must update"
            assert shared_flat in optimizers[1].state
            assert optimizers[1].state[shared_flat]["step"] == step + 1
            with FSDP.summon_full_params(wrapped, recurse=True, writeback=False):
                assert (
                    candidate.model.understander.lm_head.weight
                    is candidate.model.understander.model.language_model.embed_tokens.weight
                )
            report["steps"].append(
                {
                    "step": step + 1,
                    "loss": float(actual["loss"].detach()),
                    "forward_exact": True,
                    "gradient_shards_exact": gradients,
                    "updated_parameter_shards_exact": parameters,
                    "action_head_updated": True,
                    "shared_parameter_identity_preserved": True,
                    "shared_optimizer_state_copies": 1,
                }
            )
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
        if checkpoint_root is not None:
            # Read the real full FSDP state, then use the existing portable
            # checkpoint writer/loader. Do not serialize live FSDP wrappers.
            state = wrapped.state_dict()
            restored = _model(checkpointing)
            restored.load_state_dict({name.removeprefix("model."): value for name, value in state.items()})
            restored.save_pretrained(checkpoint_root)
            from enactive.core.checkpoint.export import write_policy_export_contract
            from enactive.core.checkpoint.metadata import build_parameter_storage_metadata

            storage = build_parameter_storage_metadata(
                restored.named_parameters(remove_duplicate=False),
                named_buffers=(
                    (name, value) for name, value in restored.named_buffers() if name in restored.state_dict()
                ),
            )
            tokenizer = checkpoint_root.parent / "tokenizer.model"
            tokenizer.write_bytes(b"fixture tokenizer resource")
            write_policy_export_contract(
                checkpoint_root,
                artifact_stage="initialization",
                action_horizon=3,
                runtime={"online_policy_contract": "manipulation", **storage},
                normalization_payload={name: {"q01": [-1.0, -1.0], "q99": [1.0, 1.0]} for name in ("state", "actions")},
                policy_tokenizer_path=tokenizer,
            )
            reloaded = LayerwiseModel.from_pretrained(checkpoint_root, torch_dtype="auto")
            assert (
                reloaded.understander.lm_head.weight is reloaded.understander.model.language_model.embed_tokens.weight
            )
            for name, value in restored.state_dict().items():
                torch.testing.assert_close(reloaded.state_dict()[name], value, rtol=0, atol=0, msg=name)
            report["portable_checkpoint_alias_and_full_state_exact"] = True
        report["passed"] = True
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        output = os.environ.get("ENACTIVE_FSDP_TEST_REPORT_DIR")
        if output:
            root = Path(output)
            root.mkdir(parents=True, exist_ok=True)
            name = f"vision-flat-{device.type}-rank-{rank}-checkpoint-{int(checkpointing)}.json"
            (root / name).write_text(json.dumps(report, indent=2) + "\n")


def test_matched_flat_parameter_cpu_admission(tmp_path):
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        pytest.skip("CPU admission is a standalone one-rank check")
    assert not dist.is_initialized()
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1, timeout=timedelta(minutes=2)
    )
    try:
        _run_case(torch.device("cpu"), 1, 0, False, checkpoint_root=tmp_path / "checkpoint")
    finally:
        dist.destroy_process_group()


def test_matched_owner_preserves_parameters_and_output_tensor_identity():
    model = _model(False)
    before = {name: (id(parameter), parameter.dtype) for name, parameter in model.named_parameters()}
    keys = list(model.state_dict())
    flow = model.generator.flow_model
    observed = []
    flow.register_forward_hook(lambda _module, _inputs, output: observed.append(output))
    EnactiveSFTPolicy(model)
    EnactiveSFTPolicy(model)
    assert sum(hook is _matched_fsdp_mapping_output for hook in flow._forward_hooks.values()) == 1
    assert before == {name: (id(parameter), parameter.dtype) for name, parameter in model.named_parameters()}
    assert keys == list(model.state_dict())
    output = model(**joint_batch())
    assert type(output) is dict
    assert output["loss_action"] is observed[0]["loss"]
    assert model.understander.lm_head.weight is model.understander.model.language_model.embed_tokens.weight
    assert not hasattr(model.understander.lm_head, "_fsdp_wrap_name")
    assert not hasattr(model.understander.model.language_model.embed_tokens, "_fsdp_wrap_name")


def test_matched_rejects_incompatible_shared_storage_without_untying():
    model = torch.nn.Module()
    model.a = torch.nn.Linear(2, 2, bias=False, dtype=torch.float32)
    model.b = torch.nn.Linear(2, 2, bias=False, dtype=torch.float32)
    model.b.weight = model.a.weight
    model.c = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    model.d = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    model.d.weight = model.c.weight
    with pytest.raises(ValueError, match="one storage dtype"):
        EnactiveSFTPolicy(model)
    assert model.a.weight is model.b.weight
    assert model.c.weight is model.d.weight


@pytest.mark.skipif(
    os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1" or not torch.cuda.is_available(),
    reason="Explicit opt-in and CUDA required",
)
@pytest.mark.parametrize("checkpointing", [False, True])
def test_matched_two_rank_flat_parameter_gradients_and_updates(fsdp_process_group, checkpointing):
    world_size, rank, _local_rank, device = fsdp_process_group
    assert world_size == 2, "Run this acceptance test with torchrun --nproc-per-node=2"
    _run_case(device, world_size, rank, checkpointing)
