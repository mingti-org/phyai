"""Exact optimizer/export acceptance for optional matched FSDP ownership.

The reference is the existing flattened precision-leaf graph and RLinf's
actual clipping owner. This checks every logical tensor, never a sample.
"""

from copy import deepcopy
from contextlib import nullcontext
from datetime import timedelta
from functools import partial
import hashlib
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

from enactive.training.rl.policies.sft_matched import EnactiveSFTPolicy
from enactive.modeling.ops.arithmetic_spec import GELU_ERF_TORCH, GLU_PRODUCT_COMPILE
from tools.ci.test_joint_training_attention import _to_device
from tools.ci.test_joint_training_attention_fsdp import fsdp_process_group as _fsdp_process_group
from tools.ci.test_pi_mixed_precision_contract import joint_batch
from tools.ci.test_vision_projection_flat_fsdp import _model


fsdp_process_group = _fsdp_process_group
GROUPED_STRATEGIES = ("grouped_preserve_clip", "decoder_grouped_preserve_clip", "flow_grouped_preserve_clip")
DECODER_STRATEGIES = ("decoder_grouped_preserve_clip", "flow_grouped_preserve_clip")
REDUCTION_STRATEGIES = ("flat", "logical_groups")


class _PreparedPolicy(EnactiveSFTPolicy):
    """Keep actual ownership/forward hooks, supplying canonical test inputs."""

    def forward(self, **batch):
        return dict(self.model(**batch))


def _clean(name):
    return name.replace("_fsdp_wrapped_module.", "").removesuffix("._fsdp_wrapped_module")


def _logical_snapshot(wrapped, optimizer=None):
    """Split actual NO_SHARD flat storage into every unique logical tensor."""
    values = {}
    for owner_name, owner in wrapped.named_modules():
        if not isinstance(owner, FSDP) or owner._handle is None:
            continue
        assert not owner._handle.uses_sharded_strategy
        flat = owner._handle.flat_param
        assert flat.numel() == sum(flat._numels)
        offset = 0
        state = optimizer.state.get(flat) if optimizer is not None else None
        for fqn, size, shape in zip(flat._fqns, flat._numels, flat._shapes, strict=True):
            name = ".".join(filter(None, (_clean(owner_name), _clean(fqn))))
            assert name not in values, f"Duplicate optimizer ownership: {name}"
            region = slice(offset, offset + size)
            row = {
                "parameter": flat.detach()[region].reshape(shape).clone(),
                "gradient": None if flat.grad is None else flat.grad.detach()[region].reshape(shape).clone(),
                "optimizer": None,
            }
            if state:
                row["optimizer"] = {
                    key: (
                        value.detach().clone() if value.numel() == 1 else value.detach()[region].reshape(shape).clone()
                    )
                    for key, value in state.items()
                }
            values[name] = row
            offset += size
    return values


def _assert_exact(actual, expected, path="root"):
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor), path
        assert actual.dtype == expected.dtype, path
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=path)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), path
        for key in expected:
            _assert_exact(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected, err_msg=path)
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected), path
        for index, (value, reference) in enumerate(zip(actual, expected, strict=True)):
            _assert_exact(value, reference, f"{path}[{index}]")
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _template():
    model = _model(False)
    model.config.apply_operators_override({"gelu": GELU_ERF_TORCH, "glu": GLU_PRODUCT_COMPILE})
    model._configure_pi_model_numerics()
    model.rlt_module.configure_sdpa_backend("math")
    model.config.rlt["sdpa_backend"] = "math"
    return model


def _wrap(policy, device):
    return FSDP(
        policy,
        device_id=device,
        use_orig_params=False,
        sync_module_states=device.type == "cuda",
        sharding_strategy=ShardingStrategy.NO_SHARD,
        mixed_precision=MixedPrecision(param_dtype=None, reduce_dtype=None, buffer_dtype=None),
        auto_wrap_policy=partial(
            lambda_auto_wrap_policy,
            lambda_fn=lambda module: getattr(module, "_fsdp_wrap_name", None) == "matched_precision_leaf",
        ),
    )


def _native_clip(wrapped, max_norm):
    # NO_SHARD takes the real original torch clipping branch. The strategy's
    # device expression is never used to cast a tensor in this branch.
    from omegaconf import OmegaConf
    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy

    cfg = OmegaConf.create({"optim": {"clip_grad": max_norm}})
    return FSDPStrategy.clip_grad_norm_(SimpleNamespace(cfg=cfg), model=wrapped)


def _optimizer(wrapped):
    """Actual RLinf optimizer, including NO_SHARD fused CUDA and warmup state."""
    from omegaconf import OmegaConf
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    cfg = OmegaConf.create(
        {
            "optim": {
                "lr": 0.001,
                "value_lr": 0.001,
                "adam_beta1": 0.9,
                "adam_beta2": 0.95,
                "adam_eps": 1e-8,
                "weight_decay": 0.01,
            },
            "fsdp_config": {"sharding_strategy": "no_shard"},
        }
    )
    owner = SimpleNamespace(_cfg=cfg, store_requires_grad_param_name=[], _logger=logging.getLogger(__name__))
    return FSDPModelManager.build_optimizer(owner, wrapped)


def _manager(wrapped, optimizer, device, *, grouped):
    from omegaconf import OmegaConf
    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy
    from enactive.training.rl.policies.sft_fsdp import GroupedClipStrategy, NativeCheckpointStrategy

    cfg = OmegaConf.create({"optim": {"clip_grad": 0.03125}, "fsdp_config": {"save_full_model_weights": True}})
    strategy = NativeCheckpointStrategy(FSDPStrategy(cfg, dist.get_world_size()), checkpoint_format="local_shard")
    if grouped:
        strategy = GroupedClipStrategy(strategy)
    return SimpleNamespace(
        model=wrapped,
        optimizer=optimizer,
        optimizer_steps=0,
        grad_scaler=torch.amp.GradScaler(device.type, enabled=False),
        _strategy=strategy,
        critic_warmup_steps=0,
        _cfg=cfg,
        device=device,
        is_weight_offloaded=False,
        is_optimizer_offloaded=False,
        lr_scheduler=torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9),
        _logger=logging.getLogger(__name__),
    )


def _batch(step, micro, rank, device):
    # Rank- and micro-specific images/actions make all-reduce/accumulation real.
    torch.manual_seed(730 + 100 * step + 10 * rank + micro)
    batch = joint_batch()
    batch["action_input"]["action"].add_(0.031 * rank + 0.017 * step + 0.007 * micro)
    batch["noise"].add_(0.09 * rank + 0.025 * step + 0.011 * micro)
    batch["time"].fill_(0.2 + 0.03 * step + 0.01 * micro)
    return _to_device(batch, device)


def _check_alias(wrapped, optimizer):
    flat = wrapped._handle.flat_param
    assert len(flat._shared_param_infos) == 1
    assert sum(parameter is flat for group in optimizer.param_groups for parameter in group["params"]) == 1
    with FSDP.summon_full_params(wrapped, recurse=True, writeback=False):
        model = wrapped.module.model
        assert model.understander.lm_head.weight is model.understander.model.language_model.embed_tokens.weight


def _decoder_owners(wrapped):
    model = wrapped.module.model
    flow = model.generator.flow_model
    decoder = flow._decoder()
    return {"prefix": list(decoder.layers(flow._ensure_bound())), "suffix": list(decoder.layers(flow.generator_model))}


def _observe_grouped_decoder_calls(wrapped, counts):
    """Assert actual mixed-precision FSDP owners, then observe real __call__."""
    handles = []
    for role, layers in _decoder_owners(wrapped).items():
        for index, layer in enumerate(layers):
            key = f"{role}.{index}"
            counts.setdefault(key, 0)
            assert isinstance(layer, FSDP), key
            assert getattr(type(layer.module), "_enactive_decoder_base", None) is not None, key
            assert layer._handle.flat_param.dtype == torch.bfloat16, key
            for name in ("input_layernorm", "post_attention_layernorm"):
                norm = getattr(layer.module, name)
                if role == "prefix":
                    assert isinstance(norm, FSDP), (key, name)
                    assert norm._handle.flat_param.dtype == torch.float32, (key, name)
                else:
                    assert not list(norm.parameters()), (key, name)

            def observe(_module, _args, kwargs, key=key):
                assert "_enactive_fn" in kwargs, key
                counts[key] += 1

            handles.append(layer.register_forward_pre_hook(observe, with_kwargs=True))
    return handles


def _observe_grouped_flow_calls(wrapped, counts):
    flow = wrapped.module.model.generator.flow_model
    assert isinstance(flow, FSDP) and flow._handle.flat_param.dtype == torch.float32
    contract = wrapped.module._matched_fsdp_wrap_receipt["flow_projection_owner"]
    assert contract["version"] == 1 and contract["original_action_flat_contiguous"]
    assert isinstance(flow.state_proj, FSDP)
    expected = {"action_in_proj.weight", "action_in_proj.bias", "action_out_proj.weight", "action_out_proj.bias"}
    expected.update(f"{name}.{key}" for name in contract["promoted"] for key in ("weight", "bias"))
    assert set(flow._handle.flat_param._fqns) == expected
    handles = []
    for name in contract["promoted"]:
        module = flow.module.get_submodule(name)
        assert type(module) is torch.nn.Linear and list(module.parameters()) == []
        assert module.weight.dtype == module.bias.dtype == torch.float32
        counts.setdefault(name, 0)

        def observe(_module, args, output, name=name):
            assert args[0].dtype == output.dtype == torch.float32
            counts[name] += 1

        handles.append(module.register_forward_hook(observe))
    return handles


def _assert_flow_gradient_presence(snapshot, wrapped):
    prefix = "model.generator.flow_model."
    for name in wrapped.module._matched_fsdp_wrap_receipt["flow_projection_owner"]["promoted"]:
        for key in ("weight", "bias"):
            assert snapshot[prefix + name + "." + key]["gradient"] is not None
    for key in ("weight", "bias"):
        assert snapshot[prefix + "state_proj." + key]["gradient"] is None


def _assert_last_prefix_unused(snapshot, wrapped):
    last = len(_decoder_owners(wrapped)["prefix"]) - 1
    prefix = f"model.understander.model.language_model.layers.{last}."
    unused = [
        name
        for name in snapshot
        if name.startswith(prefix)
        and any(name.startswith(prefix + part) for part in ("self_attn.o_proj.", "mlp.", "post_attention_layernorm."))
    ]
    unused.extend(name for name in snapshot if name.startswith("model.understander.model.language_model.norm."))
    assert unused, "The final-prefix unused-gradient fixture must be exercised"
    assert all(snapshot[name]["gradient"] is None for name in unused), unused
    query = snapshot[prefix + "self_attn.q_proj.weight"]["gradient"]
    assert query is not None and not torch.count_nonzero(query), "Joint final-prefix Q is used with a zero cotangent"
    return unused


def _observe_visual_compute(wrapped, observations):
    vision = wrapped.module.model.understander.model.vision_tower.vision_model
    handles = [
        vision.embeddings.register_forward_hook(
            lambda _module, _args, output: observations.append(("stem", str(output.dtype)))
        )
    ]

    def observe_encoder(_module, _args, kwargs):
        observations.append(("encoder", str(kwargs["inputs_embeds"].dtype)))

    handles.append(vision.encoder.register_forward_pre_hook(observe_encoder, with_kwargs=True))
    contract = getattr(wrapped.module, "_matched_fsdp_wrap_receipt", {})
    if contract.get("vision_attention_owner") == "encoder_layer":
        assert contract["vision_attention_owner_version"] == 1
        assert len(contract["vision_attention_owner_layers"]) == len(vision.encoder.layers)
        for layer in vision.encoder.layers:
            assert isinstance(layer, FSDP)
            assert layer._handle.flat_param.dtype == torch.bfloat16
            attention = layer.module.self_attn
            assert not isinstance(attention, FSDP)
            assert attention._enactive_qkv_parent_precision_owner
            assert list(attention.q_proj.parameters()) == []
            assert attention.q_proj.weight.dtype == torch.bfloat16
    return handles


def _install_reduction_through_worker(wrapped, output, *, tensor_view_setter="checked"):
    """Execute the formal worker initializer after actual FSDP allocation."""
    from unittest.mock import patch
    from omegaconf import OmegaConf
    from tools.ci import pi05_maniskill_stage1 as stage1

    output.mkdir(parents=True, exist_ok=True)
    worker = object.__new__(stage1.EnactiveVlaSftWorker)
    worker.cfg = OmegaConf.create(
        {
            "enactive_sft": {
                "fsdp_wrap_strategy": wrapped.module.fsdp_wrap_strategy,
                "fsdp_tensor_view_setter": tensor_view_setter,
                "fsdp_reduction_strategy": "logical_groups",
                "checkpoint_format": "local_shard",
                "output": str(output),
                "compute": {},
            },
            "actor": {"fsdp_config": {"strategy": "fsdp", "sharding_strategy": "no_shard", "use_orig_params": False}},
        }
    )
    worker.model = wrapped
    worker._rank, worker._world_size = dist.get_rank(), dist.get_world_size()
    worker._strategy = SimpleNamespace(cfg=OmegaConf.create({"optim": {"clip_grad": 0.03125}}))

    def observe_first_forward(model, *_args, **_kwargs):
        assert model._comm_hook is not None, "Install must precede the first-forward observer"

    # Only Ray/resource allocation and unrelated runtime reporting are excluded;
    # actual FSDP, owner installation and worker contract methods execute.
    with (
        patch.object(stage1.FSDPVlaSftWorker, "init_worker", lambda _self: None),
        patch.object(stage1, "configure_compute", lambda _config: {}),
        patch.object(stage1, "observe_first_forward", observe_first_forward),
    ):
        worker.init_worker()
    contract = worker._fsdp_wrap_contract()
    assert contract["gradient_reduction"]["strategy"] == "logical_groups"
    assert contract["gradient_reduction"]["world_size"] == dist.get_world_size()
    assert json.loads((output / f"fsdp-wrap-rank-{dist.get_rank()}.json").read_text()) == contract
    return worker


def _run_case(
    device, world_size, rank, *, grouped_factory, output_root, reduction_strategy="flat", baseline_factory=None
):
    """Three full updates plus native optimizer restore and a fourth update."""
    os.environ.setdefault("LOCAL_RANK", str(rank))
    template = _template()
    baseline_policy = (baseline_factory or _PreparedPolicy)(deepcopy(template).to(device))
    baseline_grouped = baseline_policy.fsdp_wrap_strategy in GROUPED_STRATEGIES
    baseline = _wrap(baseline_policy, device)
    grouped = _wrap(grouped_factory(deepcopy(template).to(device)), device)
    reduction_worker = None
    if reduction_strategy == "logical_groups":
        reduction_worker = _install_reduction_through_worker(grouped, output_root / "worker-initial")
        if baseline_grouped:
            _install_reduction_through_worker(baseline, output_root / "worker-baseline")
    strategy = grouped.module.fsdp_wrap_strategy
    visual_observations = [[], []]
    visual_hooks = [
        _observe_visual_compute(model, observations)
        for model, observations in zip((baseline, grouped), visual_observations, strict=True)
    ]
    decoder_calls, decoder_hooks = {}, []
    if strategy in DECODER_STRATEGIES:
        decoder_hooks = _observe_grouped_decoder_calls(grouped, decoder_calls)
    flow_calls, flow_hooks = {}, []
    if strategy == "flow_grouped_preserve_clip":
        flow_hooks = _observe_grouped_flow_calls(grouped, flow_calls)
    n_baseline = sum(isinstance(module, FSDP) for module in baseline.modules())
    n_grouped = sum(isinstance(module, FSDP) for module in grouped.modules())
    if baseline_factory is None:
        assert n_grouped < n_baseline
    optimizers = [_optimizer(model) for model in (baseline, grouped)]
    managers = [
        _manager(model, optimizer, device, grouped=index == 1 or baseline_grouped)
        for index, (model, optimizer) in enumerate(zip((baseline, grouped), optimizers, strict=True))
    ]
    report = {
        "passed": False,
        "device": str(device),
        "world_size": world_size,
        "rank": rank,
        "fsdp_wrap_strategy": strategy,
        "fsdp_reduction_strategy": reduction_strategy,
        "wrap_contract": grouped.module._matched_fsdp_wrap_receipt,
        "fsdp_owners": {"baseline": n_baseline, "grouped": n_grouped},
        "sharding_strategy": "NO_SHARD",
        "parameter_precision": "mixed BF16/FP32",
        "actual_optimizer_fused": [optimizer.defaults["fused"] for optimizer in optimizers],
        "rtol": 0,
        "atol": 0,
        "steps": [],
        "task_learning_proven": False,
    }
    import enactive.training.rl.policies.sft_matched as policy_owner
    import enactive.training.rl.policies.sft_fsdp as clipping_owner
    import enactive.modeling.models.common.runtime_dtype as dtype_owner
    import enactive.modeling.components.vlm.layer_call as layer_call_owner
    import enactive.modeling.components.vlm.paligemma as visual_host_owner
    import enactive.training.rl.policies.sft_comm as communication_owner

    report["loaded_sources"] = {}
    for module in (policy_owner, clipping_owner, dtype_owner, layer_call_owner, visual_host_owner, communication_owner):
        path = Path(module.__file__).resolve()
        expected_root = os.environ.get("ENACTIVE_TEST_SOURCE_ROOT")
        if expected_root:
            assert path.is_relative_to(Path(expected_root).resolve()), path
        report["loaded_sources"][module.__name__] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        report["gpu"] = {"name": properties.name, "uuid": str(properties.uuid)}
        expected_uuids = os.environ.get("ENACTIVE_TEST_GPU_UUIDS")
        if expected_uuids:
            expected_uuid = json.loads(expected_uuids)[int(os.environ["LOCAL_RANK"])]
            assert str(properties.uuid).removeprefix("GPU-") == expected_uuid.removeprefix("GPU-")
    initial = _logical_snapshot(baseline)
    _assert_exact(_logical_snapshot(grouped), initial, "initial")
    rank_pixels = _batch(0, 0, rank, torch.device("cpu"))["pixel_values"]
    digest = hashlib.sha256(rank_pixels.numpy().tobytes()).hexdigest()
    digests = [None] * world_size
    dist.all_gather_object(digests, digest)
    assert len(set(digests)) == world_size
    report["rank_input_sha256"] = digests
    try:
        for step in range(4):
            losses = [[], []]
            for micro in range(2):
                batch = _batch(step, micro, rank, device)
                for index, model in enumerate((baseline, grouped)):
                    output = model(**batch)
                    losses[index].append(
                        {key: output[key].detach().clone() for key in ("loss", "loss_action", "loss_representation")}
                    )
                    # Match the current original worker: backward accumulation
                    # context is entered after forward; do not silently change it.
                    context = model.no_sync() if micro == 0 else nullcontext()
                    with context:
                        (output["loss"] / 2).backward()
            for micro in range(2):
                _assert_exact(losses[1][micro], losses[0][micro], f"step{step}.loss{micro}")
            before = _logical_snapshot(baseline, optimizers[0])
            _assert_exact(_logical_snapshot(grouped, optimizers[1]), before, f"step{step}.preclip")
            if strategy in DECODER_STRATEGIES:
                report["last_prefix_None_parameters"] = _assert_last_prefix_unused(before, grouped)
            if strategy == "flow_grouped_preserve_clip":
                _assert_flow_gradient_presence(before, grouped)
            # Observe the actual original manager at the optimizer entry,
            # after its strategy's clip callback and before Adam changes state.
            from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

            postclip, norms = [], []
            for manager in managers:

                def observe(_optimizer, _args, _kwargs, owner=manager, observed=postclip):
                    observed.append(_logical_snapshot(owner.model, owner.optimizer))

                handle = manager.optimizer.register_step_pre_hook(observe)
                try:
                    norm, _ = FSDPModelManager.optimizer_step(manager)
                    norms.append(norm)
                finally:
                    handle.remove()
            norm_expected, norm_actual = norms
            assert norm_actual == norm_expected, (step, norm_actual, norm_expected)
            assert norm_expected > 0.03125, "The acceptance fixture must actually clip gradients"
            assert len(postclip) == 2
            _assert_exact(postclip[1], postclip[0], f"step{step}.postclip")
            for model, optimizer in zip((baseline, grouped), optimizers, strict=True):
                _check_alias(model, optimizer)
            after = _logical_snapshot(baseline, optimizers[0])
            _assert_exact(_logical_snapshot(grouped, optimizers[1]), after, f"step{step}.Adam")
            assert any(not torch.equal(value["parameter"], initial[name]["parameter"]) for name, value in after.items())
            report["steps"].append(
                {
                    "step": step + 1,
                    "logical_tensors": len(after),
                    "unique_elements": sum(row["parameter"].numel() for row in after.values()),
                    "norm": norm_actual,
                    "preclip_postclip_Adam_parameters_exact": True,
                    "gradient_None_count": sum(row["gradient"] is None for row in after.values()),
                    "optimizer_absent_count": sum(row["optimizer"] is None for row in after.values()),
                }
            )
            for manager in managers:
                manager.lr_scheduler.step()
            _assert_exact(managers[1].lr_scheduler.state_dict(), managers[0].lr_scheduler.state_dict(), "scheduler")
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            if step == 2 and device.type == "cuda":
                from rlinf.utils.utils import get_rng_state

                # Use the original manager with the formal explicit format
                # adapter and native local_shard checkpoint lifecycle,
                # including its scheduler/RNG persistence and full-weight save.
                checkpoint = output_root / "native-resume"
                saved_rng = get_rng_state()
                FSDPModelManager.save_checkpoint(managers[1], str(checkpoint), step=3)
                restored = _wrap(grouped_factory(deepcopy(template).to(device)), device)
                if reduction_strategy == "logical_groups":
                    restored_worker = _install_reduction_through_worker(restored, output_root / "worker-restored")
                    assert restored_worker._fsdp_wrap_contract() == reduction_worker._fsdp_wrap_contract()
                for handle in visual_hooks[1]:
                    handle.remove()
                visual_hooks[1] = _observe_visual_compute(restored, visual_observations[1])
                if strategy in DECODER_STRATEGIES:
                    for handle in decoder_hooks:
                        handle.remove()
                    decoder_hooks = _observe_grouped_decoder_calls(restored, decoder_calls)
                if strategy == "flow_grouped_preserve_clip":
                    for handle in flow_hooks:
                        handle.remove()
                    flow_hooks = _observe_grouped_flow_calls(restored, flow_calls)
                restored_optim = _optimizer(restored)
                restored_manager = _manager(restored, restored_optim, device, grouped=True)
                FSDPModelManager.load_checkpoint(restored_manager, str(checkpoint))
                _assert_exact(
                    _logical_snapshot(restored, restored_optim),
                    _logical_snapshot(grouped, optimizers[1]),
                    "native_resume",
                )
                _assert_exact(
                    restored_manager.lr_scheduler.state_dict(),
                    managers[1].lr_scheduler.state_dict(),
                    "native_resume.scheduler",
                )
                _assert_exact(get_rng_state(), saved_rng, "native_resume.rng")
                grouped, optimizers[1] = restored, restored_optim
                managers[1] = restored_manager
                report["native_manager_local_shard_optimizer_scheduler_rng_resume_exact"] = True
                report["checkpoint_format"] = "local_shard"
                report["resume_limits"] = "Fixed per-rank fixture; actual dataloader cursor is outside this test"
            elif step == 2:
                report["native_manager_local_shard_optimizer_scheduler_rng_resume_exact"] = False
                report["resume_limits"] = (
                    "CPU covers updates/export only; original CUDA RNG checkpoint lifecycle is tested on GPU"
                )
        if strategy in DECODER_STRATEGIES:
            assert decoder_calls and all(value == 8 for value in decoder_calls.values()), decoder_calls
            report["real_decoder_call_counts"] = decoder_calls
            report["decoder_BF16_prefix_norm_FP32_owners_verified"] = True
        if strategy == "flow_grouped_preserve_clip":
            assert flow_calls and all(value == 8 for value in flow_calls.values()), flow_calls
            report["flow_FP32_projection_call_counts"] = flow_calls
            report["flow_projection_gradients_present_state_None_verified"] = True
        assert visual_observations[0] and visual_observations[0] == visual_observations[1]
        assert set(visual_observations[1]) == {("stem", "torch.float32"), ("encoder", "torch.bfloat16")}
        report["vision_compute_boundaries"] = {
            "all_microbatches_exact_dtype": True,
            "observations": visual_observations[1],
        }
        if reduction_worker is not None:
            report["formal_worker_reduction_contract"] = reduction_worker._fsdp_wrap_contract()["gradient_reduction"]
        report["passed"] = True
        return template, grouped.state_dict(), report
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        for handle in decoder_hooks:
            handle.remove()
        for handles in visual_hooks:
            for handle in handles:
                handle.remove()
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / f"rank-{rank}-{device.type}.json").write_text(json.dumps(report, indent=2) + "\n")


def _portable_roundtrip(template, full_state, output_root):
    """Use the formal Stage1 exporter and public loader on trained full state."""
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.core.checkpoint.metadata import build_parameter_storage_metadata
    from enactive.modeling.models.common.registry import load_enactive_model
    from tools.ci.pi05_maniskill_stage1 import export_stage1_policy

    source = output_root / "initializer"
    template.save_pretrained(source)
    tokenizer = output_root / "tokenizer.model"
    tokenizer.write_bytes(b"focused test tokenizer resource")
    storage = build_parameter_storage_metadata(template.named_parameters(remove_duplicate=False))
    write_policy_export_contract(
        source,
        artifact_stage="initialization",
        action_horizon=3,
        runtime={"online_policy_contract": "manipulation", **storage},
        normalization_payload={name: {"q01": [-1.0, -1.0], "q99": [1.0, 1.0]} for name in ("state", "actions")},
        policy_tokenizer_path=tokenizer,
    )
    actor = output_root / "actor"
    (actor / "model_state_dict").mkdir(parents=True)
    torch.save(full_state, actor / "model_state_dict/full_weights.pt")
    names = tuple(name for name, _ in template.named_parameters(remove_duplicate=False))
    spec = {name: (tuple(value.shape), value.dtype) for name, value in template.state_dict().items()}
    receipt = export_stage1_policy(
        template,
        source=source,
        save_path=actor,
        state_spec=spec,
        parameter_names=names,
        step=4,
        action_dim=2,
        num_inference_steps=5,
    )
    restored = load_enactive_model(receipt["policy"], torch_dtype="auto")
    expected = {name.removeprefix("model."): value.cpu() for name, value in full_state.items()}
    _assert_exact(dict(restored.state_dict()), expected, "portable_export")
    assert restored.understander.lm_head.weight is restored.understander.model.language_model.embed_tokens.weight
    assert restored.generator.config.generator_cfg.num_inference_timesteps == 5
    assert restored.config.rlt == template.config.rlt
    return {
        "all_values_dtypes_exact": True,
        "shared_alias_exact": True,
        "runtime_steps": 5,
        "policy_export_receipt": receipt,
    }


def _grouped_factory(model):
    return _PreparedPolicy(model, fsdp_wrap_strategy="grouped_preserve_clip")


def _grouped_clip(wrapped, max_norm):
    from enactive.training.rl.policies.sft_fsdp import clip_grad_norm_preserving_groups_

    result = clip_grad_norm_preserving_groups_(wrapped, max_norm, norm_type=2.0)
    assert isinstance(result, torch.Tensor)
    return result.cpu().item()


def _prior_compute_dtype(reference, module):
    """Independent original contract for unchanged ordinary/custom modules."""
    if torch.is_autocast_enabled(reference.device.type):
        return torch.get_autocast_dtype(reference.device.type)
    for parameter in module.parameters():
        if parameter.is_floating_point():
            return parameter.dtype
    return reference.dtype


@pytest.mark.parametrize("parameter_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_linear_compute_dtype_preserves_standard_and_custom_contract(parameter_dtype, autocast, custom):
    from enactive.modeling.models.common.runtime_dtype import resolve_runtime_compute_dtype

    class CustomLinear(torch.nn.Linear):
        def __init__(self):
            super().__init__(4, 4, dtype=parameter_dtype)
            # A custom storage enumerator is part of the old fallback contract;
            # the plain Linear fast path must not reinterpret that subclass.
            other = torch.bfloat16 if parameter_dtype == torch.float32 else torch.float32
            self.compute_reference = torch.nn.Parameter(torch.ones(1, dtype=other))

        def parameters(self, recurse=True):
            yield self.compute_reference
            yield from super().parameters(recurse=recurse)

    layer = CustomLinear() if custom else torch.nn.Linear(4, 4, dtype=parameter_dtype)
    reference = torch.ones(1, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        assert resolve_runtime_compute_dtype(reference, module=layer) == _prior_compute_dtype(reference, layer)


def test_linear_compute_dtype_actual_flattened_owner_red_green(tmp_path):
    from enactive.modeling.models.common.runtime_dtype import resolve_runtime_compute_dtype

    class Parent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4, dtype=torch.bfloat16)

        def forward(self, value, legacy):
            assert list(self.linear.parameters()) == [], "Must exercise real use_orig_params=False flattening"
            dtype = (
                _prior_compute_dtype(value, self.linear)
                if legacy
                else resolve_runtime_compute_dtype(value, module=self.linear)
            )
            return self.linear(value.to(dtype))

    assert not dist.is_initialized()
    dist.init_process_group(
        "gloo",
        init_method=f"file://{tmp_path / 'dtype-rendezvous'}",
        rank=0,
        world_size=1,
        timeout=timedelta(minutes=1),
    )
    try:
        model = Parent()
        weights = {key: value.detach().clone() for key, value in model.linear.state_dict().items()}
        wrapped = FSDP(
            model, device_id=torch.device("cpu"), use_orig_params=False, sharding_strategy=ShardingStrategy.NO_SHARD
        )
        values = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        with pytest.raises(RuntimeError, match="same dtype|mat1 and mat2"):
            wrapped(values, True)
        actual = wrapped(values, False)
        expected = torch.nn.functional.linear(values.bfloat16(), weights["weight"], weights["bias"])
        assert actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_omission_keeps_precision_leaf_default_and_shared_weights():
    template = _template()
    default = _PreparedPolicy(deepcopy(template))
    explicit = _PreparedPolicy(deepcopy(template), fsdp_wrap_strategy="precision_leaf")

    def owners(model):
        return [
            (name, type(module).__name__)
            for name, module in model.named_modules()
            if getattr(module, "_fsdp_wrap_name", None) == "matched_precision_leaf"
        ]

    assert owners(default) == owners(explicit)
    _assert_exact(dict(default.state_dict()), dict(explicit.state_dict()))
    for policy in (default, explicit):
        assert (
            policy.model.understander.lm_head.weight
            is policy.model.understander.model.language_model.embed_tokens.weight
        )


@pytest.mark.parametrize("incompatible", ["dtype", "requires_grad", "unused_extra_leaf", "inactive_activation"])
@pytest.mark.parametrize("strategy", GROUPED_STRATEGIES)
def test_grouped_rejects_incompatible_visual_owner_without_casting(incompatible, strategy):
    model = _template()
    layer = model.understander.model.vision_tower.vision_model.encoder.layers[0]
    parameter = layer.mlp.fc1.weight
    if incompatible == "dtype":
        parameter.data = parameter.data.float()
    elif incompatible == "requires_grad":
        parameter.requires_grad_(False)
    elif incompatible == "unused_extra_leaf":
        layer.unused_extra = torch.nn.Linear(16, 16, dtype=parameter.dtype)
    else:
        mlp = model.understander.model.language_model.layers[0].mlp
        mlp.act_fn = torch.nn.Linear(16, 16, dtype=parameter.dtype)
    before = {
        name: (value.dtype, value.requires_grad, value.detach().clone()) for name, value in model.named_parameters()
    }
    with pytest.raises(ValueError):
        _PreparedPolicy(model, fsdp_wrap_strategy=strategy)
    for name, value in model.named_parameters():
        dtype, requires_grad, original = before[name]
        assert value.dtype == dtype and value.requires_grad == requires_grad
        torch.testing.assert_close(value, original, rtol=0, atol=0)


@pytest.mark.parametrize(
    "damage",
    [
        "prefix_extra_child",
        "suffix_extra_child",
        "extra_parameter",
        "partial_freeze",
        "mixed_projection_dtype",
        "shared_projection",
        "missing_call_boundary",
        "split_execution",
    ],
)
def test_decoder_grouping_rejects_unsupported_execution_without_precision_changes(damage):
    model = _template()
    flow = model.generator.flow_model
    decoder = flow._decoder()
    layer = list(decoder.layers(flow._ensure_bound()))[0]
    if damage == "prefix_extra_child":
        layer.unused_extra = torch.nn.Linear(16, 16, dtype=torch.bfloat16)
    elif damage == "suffix_extra_child":
        suffix = list(decoder.layers(flow.generator_model))[0]
        suffix.unused_extra = torch.nn.Linear(16, 16, dtype=torch.bfloat16)
    elif damage == "extra_parameter":
        layer.self_attn.register_parameter("unused_extra", torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16)))
    elif damage == "partial_freeze":
        layer.self_attn.q_proj.weight.requires_grad_(False)
    elif damage == "mixed_projection_dtype":
        layer.self_attn.q_proj.weight.data = layer.self_attn.q_proj.weight.data.float()
    elif damage == "shared_projection":
        layer.self_attn.v_proj.weight = layer.self_attn.k_proj.weight
    elif damage == "missing_call_boundary":
        layer.__class__ = type(layer)._enactive_decoder_base
    else:
        flow.config.training_attention_execution = "split"
    before = {
        name: (value.dtype, value.requires_grad, value.detach().clone()) for name, value in model.named_parameters()
    }
    with pytest.raises(ValueError):
        _PreparedPolicy(model, fsdp_wrap_strategy="decoder_grouped_preserve_clip")
    for name, value in model.named_parameters():
        dtype, requires_grad, original = before[name]
        assert value.dtype == dtype and value.requires_grad == requires_grad
        torch.testing.assert_close(value, original, rtol=0, atol=0)


@pytest.mark.parametrize(
    "invalid",
    [
        {"strategy": "fsdp2"},
        {"sharding_strategy": "full_shard"},
        {"use_orig_params": True},
        {"cpu_offload": True},
        {"amp_autocast": {"enabled": True}},
        {"mixed_precision": {"param_dtype": "bf16", "reduce_dtype": None}},
        {"mixed_precision": {"param_dtype": None, "reduce_dtype": "fp32"}},
    ],
)
def test_unsupported_runtime_geometry_rejected_before_model_allocation(invalid):
    from omegaconf import OmegaConf
    from enactive.training.rl.policies.sft_fsdp import validate_grouped_fsdp_config

    config = {
        "strategy": "fsdp",
        "sharding_strategy": "no_shard",
        "use_orig_params": False,
        "cpu_offload": False,
        "amp_autocast": {"enabled": False},
        "mixed_precision": {"param_dtype": None, "reduce_dtype": None},
    }
    config.update(invalid)
    with pytest.raises(ValueError, match="requires FSDP1"):
        validate_grouped_fsdp_config(OmegaConf.create({"fsdp_config": config}))


@pytest.mark.parametrize("strategy", ["precision_leaf", *GROUPED_STRATEGIES])
@pytest.mark.parametrize("checkpoint_format", ["dcp", "local_shard"])
def test_actual_worker_installs_strategy_and_checks_resume_before_native_loading(
    tmp_path, monkeypatch, strategy, checkpoint_format
):
    pytest.importorskip("rlinf")
    from omegaconf import OmegaConf
    from enactive.training.rl.policies.sft_fsdp import GroupedClipStrategy, NativeCheckpointStrategy
    from tools.ci import pi05_maniskill_stage1 as stage1

    # Isolate worker setup from Ray/resources. Execute the actual subclass
    # init/load methods and assert the strategy it gives native optimizer_step.
    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "init_worker", lambda self: None)
    monkeypatch.setattr(stage1, "configure_compute", lambda config: {"verified": True})
    monkeypatch.setattr(stage1, "observe_first_forward", lambda *args, **kwargs: None)
    loaded = []
    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "load_checkpoint", lambda self, path: loaded.append(path))
    worker = object.__new__(stage1.EnactiveVlaSftWorker)
    worker.cfg = OmegaConf.create(
        {
            "enactive_sft": {
                "fsdp_wrap_strategy": strategy,
                "checkpoint_format": checkpoint_format,
                "output": str(tmp_path),
                "compute": {},
            }
        }
    )
    worker._rank = 0
    worker._world_size = 2
    native_strategy = SimpleNamespace(cfg=OmegaConf.create({"optim": {"clip_grad": 0.03125}}))
    worker._strategy = native_strategy
    contract = {"strategy": strategy}
    if strategy in GROUPED_STRATEGIES:
        contract.update(logical_group_sha256="fixture-logical-groups", baseline_groups=3)
    policy = SimpleNamespace(_matched_fsdp_wrap_receipt=contract)
    worker.model = SimpleNamespace(module=policy)
    worker.init_worker()
    delegate = worker._strategy
    if strategy in GROUPED_STRATEGIES:
        assert isinstance(delegate, GroupedClipStrategy)
        delegate = delegate._delegate
    if checkpoint_format == "local_shard":
        assert isinstance(delegate, NativeCheckpointStrategy)
        assert delegate.checkpoint_format == checkpoint_format
        delegate = delegate._delegate
    assert delegate is native_strategy
    contract["checkpoint_format"] = checkpoint_format
    if checkpoint_format == "local_shard":
        contract["world_size"] = 2
    assert json.loads((tmp_path / "fsdp-wrap-rank-0.json").read_text()) == contract
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    if strategy == "precision_leaf" and checkpoint_format == "dcp":
        worker.load_checkpoint(str(checkpoint))
        assert loaded == [str(checkpoint)]  # Old checkpoints have no sidecar.
        loaded.clear()
    else:
        with pytest.raises(ValueError, match="same FSDP wrap contract"):
            worker.load_checkpoint(str(checkpoint))
        assert loaded == []
    (checkpoint / "enactive-fsdp-wrap.json").write_text(json.dumps(contract))
    worker.load_checkpoint(str(checkpoint))
    assert loaded == [str(checkpoint)]
    loaded.clear()
    if checkpoint_format == "local_shard":
        worker._world_size = 8
        with pytest.raises(ValueError, match="same FSDP wrap contract"):
            worker.load_checkpoint(str(checkpoint))
        assert loaded == []
        worker._world_size = 2
    (checkpoint / "enactive-fsdp-wrap.json").write_text(json.dumps({"strategy": "different"}))
    with pytest.raises(ValueError, match="same FSDP wrap contract"):
        worker.load_checkpoint(str(checkpoint))
    assert loaded == []


def test_decoder_vision_layout_rejects_previous_layout_before_native_restore(tmp_path, monkeypatch):
    from omegaconf import OmegaConf
    from tools.ci import pi05_maniskill_stage1 as stage1

    policy = _PreparedPolicy(_template(), fsdp_wrap_strategy="decoder_grouped_preserve_clip")
    contract = policy._matched_fsdp_wrap_receipt
    assert contract["vision_attention_owner"] == "encoder_layer"
    assert contract["vision_attention_owner_version"] == 1
    worker = object.__new__(stage1.EnactiveVlaSftWorker)
    worker.cfg = OmegaConf.create({"enactive_sft": {"checkpoint_format": "local_shard"}})
    worker._world_size = 2
    worker.model = SimpleNamespace(module=policy)
    loaded = []
    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "load_checkpoint", lambda _self, path: loaded.append(path))
    current = worker._fsdp_wrap_contract()
    previous = {key: value for key, value in current.items() if not key.startswith("vision_attention_owner")}
    sidecar = tmp_path / "enactive-fsdp-wrap.json"
    for incompatible in (
        previous,
        {**current, "vision_attention_owner_version": 2},
        {**current, "vision_attention_owner_layers": []},
    ):
        sidecar.write_text(json.dumps(incompatible))
        with pytest.raises(ValueError, match="same FSDP wrap contract"):
            worker.load_checkpoint(str(tmp_path))
        assert loaded == []
    sidecar.write_text(json.dumps(current))
    worker.load_checkpoint(str(tmp_path))
    assert loaded == [str(tmp_path)]
    for strategy in ("precision_leaf", "grouped_preserve_clip"):
        old = _PreparedPolicy(_template(), fsdp_wrap_strategy=strategy)
        assert not any(
            key.startswith("vision_attention_owner") for key in getattr(old, "_matched_fsdp_wrap_receipt", {})
        )
        for layer in old.model.understander.model.vision_tower.vision_model.encoder.layers:
            assert getattr(layer.self_attn, "_fsdp_wrap_name", None) == "matched_precision_leaf"
            assert not getattr(layer.self_attn, "_enactive_qkv_parent_precision_owner", False)


def test_flow_grouping_preserves_parameters_old_layouts_and_original_logical_groups():
    template = _template()
    order = list(template.generator.flow_model._modules)
    previous = _PreparedPolicy(deepcopy(template), fsdp_wrap_strategy="decoder_grouped_preserve_clip")
    model = deepcopy(template)
    identities = {name: id(parameter) for name, parameter in model.named_parameters(remove_duplicate=False)}
    current = _PreparedPolicy(model, fsdp_wrap_strategy="flow_grouped_preserve_clip")
    assert identities == {name: id(parameter) for name, parameter in model.named_parameters(remove_duplicate=False)}
    _assert_exact(dict(current.state_dict()), dict(previous.state_dict()))
    assert current._matched_logical_flat_groups == previous._matched_logical_flat_groups
    contract = current._matched_fsdp_wrap_receipt
    assert contract["strategy"] == "flow_grouped_preserve_clip"
    assert contract["flow_projection_owner"]["registration_order_before"] == order
    after = list(model.generator.flow_model._modules)
    assert after.index("action_out_proj") == after.index("action_in_proj") + 1
    assert (
        current.model.understander.lm_head.weight is current.model.understander.model.language_model.embed_tokens.weight
    )
    assert {key: value for key, value in contract.items() if key not in {"strategy", "flow_projection_owner"}} == {
        key: value for key, value in previous._matched_fsdp_wrap_receipt.items() if key != "strategy"
    }
    for strategy in ("precision_leaf", "grouped_preserve_clip", "decoder_grouped_preserve_clip"):
        old = _PreparedPolicy(deepcopy(template), fsdp_wrap_strategy=strategy)
        assert list(old.model.generator.flow_model._modules) == order
        assert "flow_projection_owner" not in getattr(old, "_matched_fsdp_wrap_receipt", {})
        for name in contract["flow_projection_owner"]["promoted"]:
            assert old.model.generator.flow_model.get_submodule(name)._fsdp_wrap_name == "matched_precision_leaf"


@pytest.mark.parametrize(
    "damage",
    [
        "dtype",
        "frozen",
        "shared",
        "custom_forward",
        "extra_parameter",
        "extra_subtree",
        "flow_forward",
        "extra_input_projection",
        "missing_post_projection",
        "missing_bias",
    ],
)
def test_flow_grouping_rejects_unsupported_projections_without_mutating_parameters(damage):
    model = _template()
    flow = model.generator.flow_model
    layer = flow.adarms_final_proj
    if damage == "dtype":
        layer.bfloat16()
    elif damage == "frozen":
        layer.weight.requires_grad_(False)
    elif damage == "shared":
        flow.adarms_input_proj[0].weight = layer.weight
    elif damage == "custom_forward":
        layer.forward = lambda value: value
    elif damage == "extra_parameter":
        layer.register_parameter("unused", torch.nn.Parameter(torch.ones(1)))
    elif damage == "extra_subtree":
        layer.unused = torch.nn.Linear(1, 1)
    elif damage == "extra_input_projection":
        flow.adarms_input_proj.append(torch.nn.Linear(16, 48))
    elif damage == "missing_post_projection":
        del flow.adarms_post_proj[-1]
    elif damage == "missing_bias":
        layer.bias = None
    else:
        flow.forward = lambda **kwargs: kwargs
    before = {
        name: (id(parameter), parameter.dtype, parameter.requires_grad, parameter.detach().clone())
        for name, parameter in model.named_parameters(remove_duplicate=False)
    }
    order = list(flow._modules)
    rejection = {
        "frozen": "Original matched FSDP owner is not homogeneous",
        "shared": "Matched shared parameters require one storage dtype",
    }.get(damage, "Flow grouping")
    with pytest.raises(ValueError, match=rejection):
        _PreparedPolicy(model, fsdp_wrap_strategy="flow_grouped_preserve_clip")
    assert list(flow._modules) == order
    for name, parameter in model.named_parameters(remove_duplicate=False):
        identity, dtype, trainable, value = before[name]
        assert (id(parameter), parameter.dtype, parameter.requires_grad) == (identity, dtype, trainable)
        torch.testing.assert_close(parameter, value, rtol=0, atol=0)


def test_flow_layout_resume_rejects_decoder_or_changed_order_before_native_loading(tmp_path, monkeypatch):
    from omegaconf import OmegaConf
    from tools.ci import pi05_maniskill_stage1 as stage1

    template = _template()
    policy = _PreparedPolicy(deepcopy(template), fsdp_wrap_strategy="flow_grouped_preserve_clip")
    worker = object.__new__(stage1.EnactiveVlaSftWorker)
    worker.cfg = OmegaConf.create({"enactive_sft": {"checkpoint_format": "local_shard"}})
    worker._world_size = 8
    worker.model = SimpleNamespace(module=policy)
    loaded = []
    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "load_checkpoint", lambda _self, path: loaded.append(path))
    current = worker._fsdp_wrap_contract()
    decoder = _PreparedPolicy(deepcopy(template), fsdp_wrap_strategy="decoder_grouped_preserve_clip")
    old = {**decoder._matched_fsdp_wrap_receipt, "checkpoint_format": "local_shard", "world_size": 8}
    absent = {key: value for key, value in current.items() if key != "flow_projection_owner"}
    modified = deepcopy(current)
    modified["flow_projection_owner"]["registration_order_after"].reverse()
    sidecar = tmp_path / "enactive-fsdp-wrap.json"
    for incompatible in (old, absent, modified):
        sidecar.write_text(json.dumps(incompatible))
        with pytest.raises(ValueError, match="same FSDP wrap contract"):
            worker.load_checkpoint(str(tmp_path))
        assert not loaded
    sidecar.write_text(json.dumps(current))
    worker.load_checkpoint(str(tmp_path))
    assert loaded == [str(tmp_path)]


def test_reduction_strategy_validation_preserves_default_and_rejects_unsupported():
    from omegaconf import OmegaConf
    from enactive.training.rl.policies.sft_comm import normalize_fsdp_reduction_strategy, validate_fsdp_reduction_config

    assert normalize_fsdp_reduction_strategy(None) == "flat"
    with pytest.raises(ValueError, match="fsdp_reduction_strategy"):
        normalize_fsdp_reduction_strategy("typo")
    actor = OmegaConf.create(
        {"fsdp_config": {"strategy": "fsdp", "sharding_strategy": "no_shard", "use_orig_params": False}}
    )
    validate_fsdp_reduction_config(actor, wrap_strategy="precision_leaf", reduction_strategy="flat")
    with pytest.raises(ValueError, match="explicit grouped"):
        validate_fsdp_reduction_config(actor, wrap_strategy="precision_leaf", reduction_strategy="logical_groups")
    for strategy in GROUPED_STRATEGIES:
        validate_fsdp_reduction_config(actor, wrap_strategy=strategy, reduction_strategy="logical_groups")
        for key, value in (
            ("sharding_strategy", "full_shard"),
            ("use_orig_params", True),
            ("amp_autocast", {"enabled": True}),
            ("cpu_offload", True),
            ("mixed_precision", {"reduce_dtype": "fp32"}),
        ):
            bad = deepcopy(actor)
            bad.fsdp_config[key] = value
            with pytest.raises(ValueError, match="requires FSDP1"):
                validate_fsdp_reduction_config(bad, wrap_strategy=strategy, reduction_strategy="logical_groups")
        bad = deepcopy(actor)
        bad.enable_offload = True
        with pytest.raises(ValueError, match="actor offload"):
            validate_fsdp_reduction_config(bad, wrap_strategy=strategy, reduction_strategy="logical_groups")


def test_formal_reduction_worker_registration_and_cross_layout_resume(tmp_path, monkeypatch):
    from enactive.training.rl.policies.sft_comm import install_logical_group_reduction
    from tools.ci import pi05_maniskill_stage1 as stage1

    assert not dist.is_initialized()
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'comm-rendezvous'}", rank=0, world_size=1, timeout=timedelta(minutes=2)
    )
    try:
        model = _wrap(_PreparedPolicy(_template(), fsdp_wrap_strategy="grouped_preserve_clip"), torch.device("cpu"))
        worker = _install_reduction_through_worker(model, tmp_path / "worker")
        state = model._comm_hook_state
        assert all(owner._comm_hook_state is state for owner in model.modules() if isinstance(owner, FSDP))
        assert not hasattr(state, "calls"), "Runtime counters must not enter the saved contract"
        with pytest.raises(ValueError, match="existing communication hook"):
            install_logical_group_reduction(model)
        loaded = []
        monkeypatch.setattr(stage1.FSDPVlaSftWorker, "load_checkpoint", lambda _self, path: loaded.append(path))
        contract = worker._fsdp_wrap_contract()
        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        sidecar = checkpoint / "enactive-fsdp-wrap.json"
        old = {key: value for key, value in contract.items() if key != "gradient_reduction"}
        sidecar.write_text(json.dumps(old))
        with pytest.raises(ValueError, match="same FSDP wrap contract"):
            worker.load_checkpoint(str(checkpoint))
        assert loaded == []
        for key, value in (("layout_version", 99), ("logical_group_sha256", "different"), ("world_size", 8)):
            bad = deepcopy(contract)
            bad["gradient_reduction"][key] = value
            sidecar.write_text(json.dumps(bad))
            with pytest.raises(ValueError, match="same FSDP wrap contract"):
                worker.load_checkpoint(str(checkpoint))
            assert loaded == []
        sidecar.write_text(json.dumps(contract))
        worker.load_checkpoint(str(checkpoint))
        assert loaded == [str(checkpoint)]
        loaded.clear()
        worker.cfg.enactive_sft.fsdp_reduction_strategy = "flat"
        assert worker._fsdp_wrap_contract() == old
        with pytest.raises(ValueError, match="same FSDP wrap contract"):
            worker.load_checkpoint(str(checkpoint))
        assert loaded == []
        sidecar.write_text(json.dumps(old))
        worker.load_checkpoint(str(checkpoint))
        assert loaded == [str(checkpoint)]
        leaf = _wrap(_PreparedPolicy(_template()), torch.device("cpu"))
        with pytest.raises(ValueError, match="explicit grouped"):
            install_logical_group_reduction(leaf)
        assert all(owner._comm_hook is None for owner in leaf.modules() if isinstance(owner, FSDP))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("encoder_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("autocast", [False, True])
def test_decoder_vision_layer_owner_actual_host_precision_and_amp(tmp_path, encoder_dtype, autocast):
    """Component AMP remains valid; the training strategy itself still rejects AMP."""
    from enactive.modeling.components.vlm.paligemma import PaliGemmaVisualMemoryHost

    assert not dist.is_initialized()
    dist.init_process_group(
        "gloo",
        init_method=f"file://{tmp_path / 'vision-rendezvous'}",
        rank=0,
        world_size=1,
        timeout=timedelta(minutes=2),
    )
    try:
        reference = _template()
        reference.understander.model.vision_tower.vision_model.encoder.to(encoder_dtype)
        reference.understander.model.vision_tower.vision_model.post_layernorm.to(encoder_dtype)
        reference.understander.model.multi_modal_projector.to(encoder_dtype)
        policy = _PreparedPolicy(deepcopy(reference), fsdp_wrap_strategy="decoder_grouped_preserve_clip")
        candidate = policy.model
        vision = candidate.understander.model.vision_tower.vision_model
        wrappers = []
        for index, layer in enumerate(vision.encoder.layers):
            owner = _wrap(layer, torch.device("cpu"))
            vision.encoder.layers[index] = owner
            wrappers.append(owner)
            assert sum(isinstance(module, FSDP) for module in owner.modules()) == 1
            assert list(layer.self_attn.parameters()) == []
            assert layer.self_attn.q_proj.weight.dtype == encoder_dtype
        observed = []
        vision.embeddings.register_forward_hook(lambda _module, _args, output: observed.append(("stem", output.dtype)))
        vision.encoder.register_forward_pre_hook(
            lambda _module, _args, kwargs: observed.append(("encoder", kwargs["inputs_embeds"].dtype)), with_kwargs=True
        )
        host = PaliGemmaVisualMemoryHost({"type": "native", "image_batch_size": 1})
        pixels = torch.rand(3, 3, 8, 8) * 2 - 1
        results = []
        for model in (reference, candidate):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                features, _ = host.native_image_features(model.understander, pixels)
            results.append(features)
        compute_dtype = torch.bfloat16 if autocast else encoder_dtype
        assert observed == [("stem", torch.float32), ("encoder", compute_dtype)] * 3
        for actual, expected in zip(results[1], results[0], strict=True):
            assert actual.dtype == expected.dtype
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert vision.embeddings.patch_embedding.weight.dtype == torch.float32
        assert vision.embeddings.position_embedding.weight.dtype == torch.float32
        if autocast:
            # The public strategy rejects training AMP. This checks the host's
            # existing autocast boundary, not cross-owner AMP backward equality:
            # flattened weight views change autocast caching across camera calls.
            return
        cotangents = [torch.randn_like(value) for value in results[0]]
        for features in results:
            torch.autograd.backward(features, cotangents)
        reference_vision = reference.understander.model.vision_tower.vision_model
        for index, wrapper in enumerate(wrappers):
            for name, actual in _logical_snapshot(wrapper).items():
                expected = reference_vision.encoder.layers[index].get_parameter(name)
                assert actual["gradient"] is not None and expected.grad is not None
                _assert_exact(actual["gradient"], expected.grad, f"vision.layer{index}.{name}.grad")
        for name, parameter in vision.named_parameters():
            if "_fsdp_wrapped_module" not in name:
                _assert_exact(parameter.grad, reference_vision.get_parameter(name).grad, name)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("reduction_strategy", REDUCTION_STRATEGIES)
@pytest.mark.parametrize("strategy", GROUPED_STRATEGIES)
def test_grouped_cpu_multistep_clip_Adam_and_export(tmp_path, monkeypatch, strategy, reduction_strategy):
    pytest.importorskip("rlinf")
    assert not dist.is_initialized()
    monkeypatch.setenv("LOCAL_RANK", "0")
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1, timeout=timedelta(minutes=3)
    )
    try:
        factory = partial(_PreparedPolicy, fsdp_wrap_strategy=strategy)
        template, state, report = _run_case(
            torch.device("cpu"),
            1,
            0,
            grouped_factory=factory,
            output_root=tmp_path,
            reduction_strategy=reduction_strategy,
        )
        report["portable_export"] = _portable_roundtrip(template, state, tmp_path)
        destination = Path(os.environ.get("ENACTIVE_FSDP_TEST_REPORT_DIR", str(tmp_path))) / strategy
        if reduction_strategy != "flat":
            destination /= reduction_strategy
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "cpu-multistep-and-export.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1" or not torch.cuda.is_available(),
    reason="Explicit opt-in and CUDA required",
)
@pytest.mark.parametrize("reduction_strategy", REDUCTION_STRATEGIES)
@pytest.mark.parametrize("strategy", GROUPED_STRATEGIES)
def test_grouped_multi_rank_complete_clip_Adam_and_resume(fsdp_process_group, tmp_path, strategy, reduction_strategy):
    pytest.importorskip("rlinf")
    world_size, rank, _local_rank, device = fsdp_process_group
    assert world_size >= 2, "Use torchrun with the actual target rank count for distributed acceptance"
    output = Path(os.environ.get("ENACTIVE_FSDP_TEST_REPORT_DIR", str(tmp_path))) / strategy
    if reduction_strategy != "flat":
        output /= reduction_strategy
    factory = partial(_PreparedPolicy, fsdp_wrap_strategy=strategy)
    _run_case(
        device, world_size, rank, grouped_factory=factory, output_root=output, reduction_strategy=reduction_strategy
    )
