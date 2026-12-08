"""Two-rank Gloo training across layerwise and conditioned LM paths."""

from copy import deepcopy
from datetime import timedelta
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from enactive.modeling.components.vlm.base import VLMBackend

from tools.ci.test_layerwise_lm_contract import _batch as cosmos_batch, _model as cosmos_model
from tools.ci.test_gradient_accumulation_contract import _trainer
from tools.ci.test_lm_evaluation_statistics import _pi_model
from tools.ci.test_lm_evaluation_statistics import _conditioned_model
from enactive.modeling.models.conditioned.assembly import CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES


def _batch(kind, rank, microbatch, empty):
    if kind == "video_action_flow":
        batch = cosmos_batch()
    else:
        ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids.clone())
    # One rank has no LM targets throughout the window; the other is uneven.
    if empty or rank == 0:
        batch["labels"].fill_(-100)
    else:
        batch["labels"][:, 2 + microbatch:] = -100
    return batch


def _worker(rank, rendezvous, output_dir):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", LOCAL_WORLD_SIZE="2",
                      MASTER_ADDR="127.0.0.1", MASTER_PORT="29500", ACCELERATE_USE_CPU="true",
                      CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        for kind in ("video_action_flow", "conditioned", "action_flow"):
            for ga, window in ((1, 1), (2, 2), (2, 1)):
                for empty in (False, True):
                    torch.manual_seed(72)
                    if kind == "video_action_flow":
                        model = cosmos_model()
                    elif kind == "action_flow":
                        model = _pi_model()
                        model.understander_backend = VLMBackend()
                    else:
                        model = _conditioned_model(CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES).train()
                    reference = deepcopy(model)
                    trainer = _trainer(model, output_dir, ga)
                    trainer.current_gradient_accumulation_steps = window
                    assert trainer.accelerator.num_processes == 2
                    ddp = DistributedDataParallel(model)
                    batches = [_batch(kind, rank, index, empty) for index in range(window)]
                    fetched, count = trainer.get_batch_samples(iter(batches), ga, trainer.args.device)
                    assert len(fetched) == window
                    for index, batch in enumerate(fetched):
                        torch.manual_seed(300 + 10 * rank + index)
                        trainer.training_step(ddp, batch, num_items_in_batch=count)
                    non_lm = []
                    sums = []
                    reference_count = 0
                    for other_rank in range(2):
                        for index in range(window):
                            batch = _batch(kind, other_rank, index, empty)
                            torch.manual_seed(300 + 10 * other_rank + index)
                            output = reference(**batch)
                            non_lm.append(output["loss"] - output["loss_lm"] + output["loss_action"])
                            sums.append(output["loss_lm_sum"])
                            reference_count += int(output["lm_valid_token_count"])
                    assert int(count) == reference_count
                    expected = torch.stack(non_lm).mean() + 0.5 * torch.stack(sums).sum() / max(reference_count, 1)
                    expected.backward()
                    for actual, target in zip(model.parameters(), reference.parameters()):
                        assert actual.grad is not None and torch.isfinite(actual.grad).all()
                        torch.testing.assert_close(actual.grad, target.grad, rtol=1e-5, atol=1e-6)
                    for module in (model, reference):
                        torch.optim.AdamW(module.parameters(), lr=0.001).step()
                    for actual, target in zip(model.parameters(), reference.parameters()):
                        torch.testing.assert_close(actual, target, rtol=1e-5, atol=1e-6)
                    del ddp, trainer
    finally:
        dist.destroy_process_group()


def test_two_rank_lm_repairs_match_global_token_gradients_and_adam(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path / "trainer")), nprocs=2, join=True)
