"""Opt-in two-GPU FSDP verification of recurrent memory parameter ownership."""
import os
from collections.abc import Mapping
from copy import deepcopy
from functools import partial
from itertools import product

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig, FullOptimStateDictConfig
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from enactive.core.config.accelerate_materialization import model_fsdp_wrap_classes
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.layerwise.sequence_training import EpisodeSequenceBackwardAdapter
from tools.ci.test_ttt_checkpointing import BACKENDS, memory_model


def _to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, Mapping):
        return type(value)({key: _to_device(item, device) for key, item in value.items()})
    return value


def _episode_loss(model, batch, *, rank, device):
    state = None
    loss = 0
    for step in range(2):
        current = deepcopy(batch)
        actions = current.get("actions")
        if actions is None:
            actions = current["action_input"]["action"]
        actions.add_(rank * .2 + step * .1)
        current.update(noise=torch.ones(1, 2, 4, device=device), time=torch.tensor([.5], device=device),
                       compute_lm_loss=False, memory_state=state,
                       memory_active_mask=torch.ones(1, dtype=torch.bool, device=device),
                       memory_temporal_position=torch.tensor([step], device=device), memory_create_graph=True)
        outputs = model(**current)
        loss = loss + outputs["loss"]
        state = outputs["memory_state"]
    return loss


def _checkpoint_round_trip(trainer, wrapped, optimizer, sequence, path):
    optimizer.zero_grad(set_to_none=True)
    with FSDP.state_dict_type(wrapped, StateDictType.FULL_STATE_DICT,
                             FullStateDictConfig(offload_to_cpu=False, rank0_only=False),
                             FullOptimStateDictConfig(offload_to_cpu=False, rank0_only=False)):
        torch.save({"model": wrapped.state_dict(), "optimizer": FSDP.optim_state_dict(wrapped, optimizer)}, path)
    expected_loss = trainer.training_step(wrapped, sequence)
    expected_gradients = {name: None if p.grad is None else p.grad.clone() for name, p in wrapped.named_parameters()}
    optimizer.step()
    expected_parameters = {name: p.detach().clone() for name, p in wrapped.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    saved = torch.load(path, weights_only=True)
    with FSDP.state_dict_type(wrapped, StateDictType.FULL_STATE_DICT,
                             FullStateDictConfig(offload_to_cpu=False, rank0_only=False),
                             FullOptimStateDictConfig(offload_to_cpu=False, rank0_only=False)):
        wrapped.load_state_dict(saved["model"])
        optimizer.load_state_dict(FSDP.optim_state_dict_to_load(wrapped, optimizer, saved["optimizer"]))
    actual_loss = trainer.training_step(wrapped, sequence)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    for name, parameter in wrapped.named_parameters():
        expected = expected_gradients[name]
        if expected is None:
            assert parameter.grad is None, name
        else:
            torch.testing.assert_close(parameter.grad, expected, rtol=0, atol=0, msg=name)
    optimizer.step()
    for name, parameter in wrapped.named_parameters():
        torch.testing.assert_close(parameter, expected_parameters[name], rtol=0, atol=0, msg=name)


def _trainer_smoke(rank, directory):
    from pathlib import Path
    from transformers import TrainingArguments
    from enactive.training.sft.vla_trainer import VLACoTrainer

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2",
                      LOCAL_WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT="29672")
    for core in ("action_flow", "video_action_flow"):
        model, batch = memory_model(core, "qwen3_vl")
        model.configure_training(ModelTrainingPolicy(use_gradient_checkpointing=True))
        trainer = VLACoTrainer(
            model=model, training_step_adapter=EpisodeSequenceBackwardAdapter(),
            args=TrainingArguments(
                output_dir=str(Path(directory) / core), report_to=[], local_rank=rank,
                fsdp="full_shard auto_wrap", fsdp_config={
                    "use_orig_params": True,
                    "transformer_layer_cls_to_wrap": list(model_fsdp_wrap_classes(model.config.to_dict())),
                },
            ), model_forward_kwargs={"compute_lm_loss": False},
        )
        assert trainer.is_fsdp_enabled
        wrapped = trainer.accelerator.prepare_model(model)
        assert isinstance(wrapped, FSDP)
        trainer.current_gradient_accumulation_steps = 1
        mask = torch.ones(1, 3, dtype=torch.bool)
        if rank:
            mask[0, -1] = False
        sequence = {
            "sequence_steps": [deepcopy(batch) for _ in range(3)],
            "step_mask": mask, "action_loss_mask": mask.clone(),
            "sequence_tbptt_segment_length": 2, "compute_lm_loss": False,
            "sequence_noise": torch.ones(1, 3, 2, 4), "sequence_time": torch.full((1, 3), .5),
        }
        loss = trainer.training_step(wrapped, sequence)
        assert torch.isfinite(loss)
        optimizer = torch.optim.AdamW(wrapped.parameters(), lr=1e-4)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss = trainer.training_step(wrapped, sequence)
        assert torch.isfinite(loss)
        _checkpoint_round_trip(trainer, wrapped, optimizer, sequence,
                               Path(directory) / core / f"checkpoint-{rank}.pt")
        if rank == 0:
            print(f"FSDP Trainer + checkpoint restore passed: {core}, checkpoint=True, unequal padded episodes", flush=True)
        del trainer, wrapped, model, optimizer
        torch.cuda.empty_cache()


def _worker(rank, rendezvous):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        for core, backend in product(("action_flow", "video_action_flow"), BACKENDS):
            for memory_only, checkpointed in ((False, False), (True, False), (False, True), (True, True)):
                reference, batch = memory_model(core, backend)
                sharded, _ = memory_model(core, backend)
                policy = ModelTrainingPolicy(
                    train_architecture="memory_only" if memory_only else "full",
                    tune_understander=not memory_only, tune_generator=not memory_only, tune_bridge=not memory_only,
                    use_gradient_checkpointing=checkpointed,
                )
                for model in (reference, sharded):
                    model.configure_training(policy)
                    model.to(device)
                batch = _to_device(batch, device)
                names = set(model_fsdp_wrap_classes(sharded.config.to_dict()))
                layer_types = {type(module) for module in sharded.modules() if type(module).__name__ in names}
                wrapped = FSDP(sharded, device_id=device, use_orig_params=True, sync_module_states=True,
                               auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls=layer_types))
                assert any(isinstance(module, FSDP) for module in wrapped.modules() if module is not wrapped)
                expected = sum(_episode_loss(reference, batch, rank=index, device=device) for index in range(2)) / 2
                expected.backward()
                actual = _episode_loss(wrapped, batch, rank=rank, device=device)
                actual.backward()
                mean_loss = actual.detach().clone()
                dist.all_reduce(mean_loss)
                torch.testing.assert_close(mean_loss / 2, expected.detach(), rtol=1e-5, atol=1e-6)
                with FSDP.summon_full_params(wrapped, recurse=True, writeback=False, with_grads=True):
                    for name, parameter in sharded.named_parameters():
                        reference_parameter = reference.get_parameter(name.replace("_fsdp_wrapped_module.", ""))
                        if not reference_parameter.requires_grad:
                            continue
                        expected_gradient = reference_parameter.grad
                        actual_gradient = parameter.grad
                        if expected_gradient is None:
                            assert actual_gradient is None or not actual_gradient.count_nonzero(), name
                        else:
                            assert actual_gradient is not None, name
                            torch.testing.assert_close(actual_gradient, expected_gradient, rtol=3e-4, atol=3e-6, msg=name)
                    assert sharded.generator_memory_module().layers[0].w0_fc1_weight.grad.abs().sum() > 0
                optimizer = torch.optim.AdamW(wrapped.parameters(), lr=1e-4)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                _episode_loss(wrapped, batch, rank=rank, device=device).backward()
                optimizer.zero_grad(set_to_none=True)
                mask = torch.ones(1, 3, dtype=torch.bool, device=device)
                sequence = {
                    "sequence_steps": [deepcopy(batch) for _ in range(3)],
                    "step_mask": mask, "action_loss_mask": mask.clone(),
                    "sequence_tbptt_segment_length": 2, "compute_lm_loss": False,
                    "sequence_noise": torch.ones(1, 3, 2, 4, device=device),
                    "sequence_time": torch.full((1, 3), .5, device=device),
                }

                def forward_step(step, _model=wrapped):
                    outputs = _model(**step)
                    return outputs["loss"], outputs

                def backward_fragment(loss, *, final_fragment):
                    loss.backward()

                result = EpisodeSequenceBackwardAdapter()(
                    model=wrapped, inputs=sequence, forward_step=forward_step,
                    backward_fragment=backward_fragment,
                )
                assert result["metric_backward_fragments"] == 2
                assert torch.isfinite(result["loss"])
                if rank == 0:
                    print(f"FSDP passed: {core}, backend={backend}, memory_only={memory_only}, checkpoint={checkpointed}", flush=True)
                del wrapped, sharded, reference, optimizer
                torch.cuda.empty_cache()
        _trainer_smoke(rank, rendezvous + "-trainer")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1" or torch.cuda.device_count() < 2,
                    reason="Explicit opt-in and two CUDA devices are required")
def test_ttt_fsdp_two_gpu_recurrence_gradients_and_optimizer(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)
