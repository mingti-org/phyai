"""Real nested FSDP updates on one GPU or multiple torchrun ranks."""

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
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from enactive.core.config.accelerate_materialization import model_fsdp_wrap_classes
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.ops.arithmetic_spec import RMS_NORM_FP32_EAGER
from tools.ci.test_joint_training_attention import _to_device
from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model


def _configured_model():
    template = tiny_joint_model(mixed=False)
    config = deepcopy(template.config)
    config.apply_operators_override({"rms_norm": RMS_NORM_FP32_EAGER})
    config.apply_training_attention_override("joint")
    model = LayerwiseModel(config).float()
    model.load_state_dict(template.state_dict(), strict=True)
    model.set_knowledge_insulation(False)
    model.configure_training(ModelTrainingPolicy(tune_understander=True, tune_generator=True, tune_bridge=False))
    model.configure_representation_training(enabled=True)
    assert model.config.operator("rms_norm") == RMS_NORM_FP32_EAGER
    assert model.config.to_dict()["training_attention_execution"] == "joint"
    assert model.generator.flow_model.config.training_attention_execution == "joint"
    assert "_norm" in model.understander.model.language_model.norm.__dict__
    return model.train()


def test_configured_joint_model_preserves_rlt_on_reload(tmp_path):
    model = _configured_model()
    assert model.config.rlt["input_dim"] == 16
    model.save_pretrained(tmp_path)
    restored = LayerwiseModel.from_pretrained(tmp_path)
    assert restored.config.rlt == model.config.rlt
    assert restored.config.training_attention_execution == "joint"
    for name, weight in model.rlt_module.state_dict().items():
        torch.testing.assert_close(restored.rlt_module.state_dict()[name], weight, rtol=0, atol=0)


def _average_reference_gradients(model, world_size):
    """Reference the distributed mean of distinct per-rank loss graphs."""
    if world_size == 1:
        return
    parameters = list(model.parameters())
    present = torch.tensor([p.grad is not None for p in parameters], device=parameters[0].device, dtype=torch.int32)
    dist.all_reduce(present, op=dist.ReduceOp.SUM)
    for parameter, count in zip(parameters, present.tolist(), strict=True):
        if count == 0:
            continue
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
        parameter.grad.div_(world_size)


@pytest.fixture(scope="module")
def fsdp_process_group(tmp_path_factory):
    """Keep one communicator across cases; torchrun's rendezvous store is shared."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    rendezvous = "env://" if world_size > 1 else f"file://{tmp_path_factory.mktemp('fsdp-group') / 'rendezvous'}"
    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(minutes=3)
    )
    try:
        yield world_size, rank, local_rank, device
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1" or not torch.cuda.is_available(),
    reason="Explicit opt-in and a CUDA device required",
)
@pytest.mark.parametrize("checkpointing", [False, True])
def test_joint_nested_fsdp_matches_unwrapped_gradients_and_update(fsdp_process_group, checkpointing):
    world_size, rank, local_rank, device = fsdp_process_group
    source_root = Path(__file__).resolve().parents[2]
    source_files = [
        "tools/ci/test_joint_training_attention_fsdp.py",
        "enactive/modeling/models/layerwise/action_flow/flow_matching_generator.py",
        "enactive/modeling/models/layerwise/action_flow/config.py",
        "enactive/modeling/components/vlm/normalization.py",
    ]
    report = {
        "passed": False,
        "rank": rank,
        "world_size": world_size,
        "local_rank": local_rank,
        "device": str(device),
        "checkpointing": checkpointing,
        "use_reentrant": False,
        "source_root": str(source_root),
        "source_sha256": {name: hashlib.sha256((source_root / name).read_bytes()).hexdigest() for name in source_files},
        "operators": {"rms_norm": RMS_NORM_FP32_EAGER.to_dict()},
        "training_attention_execution": "joint",
        "process_group_lifecycle": "module",
        "rtol": 0,
        "atol": 0,
        "steps": [],
    }
    try:
        models = []
        for _ in range(2):
            model = _configured_model()
            flow = model.generator.flow_model
            flow.gradient_checkpointing = checkpointing
            flow.gradient_checkpointing_kwargs = {"use_reentrant": False}
            # Initialize on CPU before moving to rank-local CUDA.
            torch.manual_seed(198)
            torch.nn.init.normal_(flow.action_out_proj.weight, std=0.1)
            models.append(model.to(device))
        reference, sharded = models
        sharded.load_state_dict(reference.state_dict())
        names = set(model_fsdp_wrap_classes(sharded.config.to_dict()))
        layer_types = {type(module) for module in sharded.modules() if type(module).__name__ in names}
        wrapped = FSDP(
            sharded,
            device_id=device,
            use_orig_params=True,
            sync_module_states=True,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls=layer_types),
        )
        assert any(isinstance(module, FSDP) for module in wrapped.modules() if module is not wrapped)
        if world_size > 1:
            assert wrapped.sharding_strategy == ShardingStrategy.FULL_SHARD
        report["sharding_strategy"] = str(wrapped.sharding_strategy)
        report["nested_fsdp_modules"] = sum(isinstance(module, FSDP) for module in wrapped.modules()) - 1
        torch.manual_seed(381 + rank)
        batch = joint_batch()
        batch["action_input"]["action"].add_(rank * 0.03)
        batch["noise"].add_(rank * 0.1)
        report["batch_seed"] = 381 + rank
        report["batch_sha256"] = hashlib.sha256(batch["pixel_values"].numpy().tobytes()).hexdigest()
        batch = _to_device(batch, device)
        # FSDP may materialize zero instead of None for unused parameters;
        # disable decay to isolate gradient ownership and the optimizer update.
        optimizers = [torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0) for model in (reference, wrapped)]
        tracked = reference.generator.flow_model.action_out_proj.weight
        for step in range(2):
            before_update = tracked.detach().clone()
            expected = reference(**batch)["loss"]
            actual = wrapped(**batch)["loss"]
            expected.backward()
            actual.backward()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            _average_reference_gradients(reference, world_size)
            nonzero_gradients = 0
            with FSDP.summon_full_params(wrapped, recurse=True, writeback=False, with_grads=True):
                for name, parameter in sharded.named_parameters():
                    ref = reference.get_parameter(name.replace("_fsdp_wrapped_module.", ""))
                    if ref.grad is None:
                        assert parameter.grad is None or not parameter.grad.count_nonzero(), name
                    else:
                        assert parameter.grad is not None and parameter.grad.isfinite().all(), name
                        torch.testing.assert_close(parameter.grad, ref.grad, rtol=0, atol=0, msg=name)
                        nonzero_gradients += int(bool(parameter.grad.count_nonzero()))
            assert nonzero_gradients > 0
            for optimizer in optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            assert not torch.equal(tracked, before_update), "The real action head must update"
            with FSDP.summon_full_params(wrapped, recurse=True, writeback=False):
                for name, parameter in sharded.named_parameters():
                    ref = reference.get_parameter(name.replace("_fsdp_wrapped_module.", ""))
                    torch.testing.assert_close(parameter, ref, rtol=0, atol=0, msg=name)
            report["steps"].append(
                {
                    "step": step + 1,
                    "loss": float(actual.detach()),
                    "nonzero_gradient_parameters": nonzero_gradients,
                    "gradients_exact": True,
                    "updated_parameters_exact": True,
                    "action_head_updated": True,
                }
            )
        report["passed"] = True
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report_dir = os.environ.get("ENACTIVE_FSDP_TEST_REPORT_DIR")
        if report_dir:
            output = Path(report_dir)
            output.mkdir(parents=True, exist_ok=True)
            path = output / f"rank-{rank}-checkpoint-{int(checkpointing)}.json"
            path.write_text(json.dumps(report, indent=2) + "\n")
