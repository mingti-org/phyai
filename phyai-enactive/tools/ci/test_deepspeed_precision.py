"""Real CPU ZeRO regression coverage, isolated from Accelerate's global state."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "stage,world_size,scenario",
    (
        (1, 1, "engine"),
        (2, 1, "engine"),
        (3, 1, "engine"),
        (2, 2, "engine"),
        (3, 2, "engine"),
        (0, 1, "trainer"),
        (2, 1, "trainer"),
    ),
)
def test_fp16_autocast_zero_clipping_overflow_and_resume(
    tmp_path: Path, stage: int, world_size: int, scenario: str
) -> None:
    """Every group/rank must use one scale, including after checkpoint reload."""

    if importlib.util.find_spec("deepspeed") is None:
        pytest.skip("Real ZeRO integration requires the optional DeepSpeed dependency")
    env = {key: value for key, value in os.environ.items() if not key.startswith(("ACCELERATE_", "FSDP_"))}
    env.update(
        CUDA_VISIBLE_DEVICES="",
        DS_ACCELERATOR="cpu",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        WORLD_SIZE=str(world_size),
        LOCAL_WORLD_SIZE=str(world_size),
        TRITON_CACHE_DIR=str(tmp_path / "triton"),
    )
    workers = []
    try:
        for rank in range(world_size):
            log = tmp_path / f"rank-{rank}.log"
            with log.open("w") as stream:
                process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), str(tmp_path), str(stage), scenario],
                    env=dict(env, RANK=str(rank), LOCAL_RANK=str(rank)),
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    cwd=Path(__file__).resolve().parents[2],
                )
            workers.append((process, log))
        for process, log in workers:
            try:
                returncode = process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                pytest.fail(f"ZeRO-{stage} CPU worker timed out:\n{log.read_text()[-16000:]}")
            assert returncode == 0, log.read_text()[-20000:]
    finally:
        for process, _ in workers:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)


def _run_worker(workspace: Path, stage: int) -> None:
    import copy
    from datetime import timedelta
    from functools import wraps

    import torch
    import torch.distributed as dist
    import deepspeed

    from enactive.training.sft.deepspeed_precision import configure_deepspeed_engine_precision

    # Exercise real Gloo collectives without compiling an optional CPU transport.
    deepspeed.ops.__compatible_ops__["deepspeed_shm_comm"] = False
    # ZeRO-3's checkpoint epilogue launches a gather per persistent parameter
    # but waits only for the last handle before exposing all output buffers.
    # Its CPU accelerator declares synchronous execution without supplying a
    # stream dependency for Gloo's background work. Complete these real CPU
    # collectives before returning; this precision test does not test overlap.
    def complete_cpu_gather(gather):
        @wraps(gather)
        def gather_and_wait(*args, **kwargs):
            work = gather(*args, **kwargs)
            if work is not None:
                work.wait()
            return work
        return gather_and_wait

    for name in ("all_gather", "all_gather_into_tensor"):
        setattr(deepspeed.comm, name, complete_cpu_gather(getattr(deepspeed.comm, name)))
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    store = dist.FileStore(str(workspace / "rendezvous"), world_size)
    ready_keys = [f"fixture-ready-{worker_rank}" for worker_rank in range(world_size)]
    store.set(ready_keys[rank], "ready")
    store.wait(ready_keys, timedelta(seconds=90))
    dist.init_process_group(
        "gloo",
        store=store,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=45),
    )
    deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)
    torch.set_num_threads(1)

    class TwoGroups(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.left = torch.nn.Linear(4, 2, bias=False)
            self.right = torch.nn.Linear(4, 2, bias=False)
            with torch.no_grad():
                self.left.weight.copy_(torch.arange(8).view(2, 4) / 16)
                self.right.weight.copy_(torch.arange(8, 16).view(2, 4) / 32)

        def forward(self, inputs, *, overflow=False):
            left = self.left(inputs)
            right = self.right(inputs * 0.5)
            assert left.dtype == right.dtype == torch.float16
            # Only the first row in one optimizer group overflows, on one
            # rank. With two ranks that row belongs only to rank 0's shard;
            # rank 1 must skip via the global overflow flag, not a local inf.
            multiplier = float("inf") if overflow else 1.0
            left_loss = (left[:, 0].float().square().mean() * multiplier + left[:, 1].float().square().mean()) / 2
            return left_loss + right.float().square().mean()

    def make_optimizer(model):
        return torch.optim.SGD(
            [
                {"params": list(model.left.parameters()), "lr": 0.125},
                {"params": list(model.right.parameters()), "lr": 0.0625},
            ],
            momentum=0.9,
        )

    config = {
        "train_micro_batch_size_per_gpu": 2,
        "gradient_accumulation_steps": 2,
        "gradient_clipping": 0.3,
        "zero_allow_untested_optimizer": True,
        "zero_optimization": {
            "stage": stage,
            "overlap_comm": False,
            "reduce_bucket_size": 64,
            "allgather_bucket_size": 64,
        },
        "fp16": {
            "enabled": False,
            "loss_scale": 0,
            "initial_scale_power": 3,
            "loss_scale_window": 1,
            "hysteresis": 1,
            "min_loss_scale": 1,
        },
        "bf16": {"enabled": False},
        "torch_autocast": {
            "enabled": True,
            "dtype": "float16",
            "lower_precision_safe_modules": [],
        },
        "data_types": {"grad_accum_dtype": "fp32"},
        "communication_data_type": "fp32",
        "steps_per_print": 10000,
    }

    def make_engine():
        model = TwoGroups()
        engine, _, _, _ = deepspeed.initialize(
            model=model, optimizer=make_optimizer(model), config=copy.deepcopy(config)
        )
        return engine

    def parameters(engine):
        with deepspeed.zero.GatheredParameters(list(engine.module.parameters())):
            return [parameter.detach().clone() for parameter in engine.module.parameters()]

    def assert_parameters(engine, expected, *, exact=False):
        for actual, reference in zip(parameters(engine), expected, strict=True):
            assert actual.dtype == torch.float32
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, reference, rtol=0 if exact else 1e-4, atol=0 if exact else 2e-6)

    def scaler_state(engine):
        return copy.deepcopy(vars(engine.optimizer.loss_scaler))

    def train_step(engine, *, overflow=False, amplitude=1.0):
        before_scale = engine.optimizer.loss_scale
        for micro_step in range(2):
            inputs = amplitude * torch.arange(8, dtype=torch.float32).view(2, 4) / (4 + micro_step * 4)
            loss = engine(inputs, overflow=overflow and rank == 0 and micro_step == 1)
            engine.backward(loss)
            engine.step()
            if micro_step == 0:
                assert engine.optimizer.loss_scale == before_scale

    reference = TwoGroups()
    reference_optimizer = make_optimizer(reference)

    def reference_step(*, amplitude=1.0):
        reference_optimizer.zero_grad()
        for micro_step in range(2):
            inputs = amplitude * torch.arange(8, dtype=torch.float32).view(2, 4) / (4 + micro_step * 4)
            with torch.autocast("cpu", dtype=torch.float16):
                loss = reference(inputs) / 2
            loss.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.3)
        reference_optimizer.step()

    try:
        engine = make_engine()
        configure_deepspeed_engine_precision(engine)
        assert engine.optimizer.loss_scale == 8
        # Exercise clipping, then let gradients stay below the same nonzero
        # clip threshold as the scale grows. Clipping otherwise masks an early
        # scale change by cancelling it out in the combined unscale factor.
        for expected_scale, amplitude in ((8, 1.0), (16, 0.125)):
            train_step(engine, amplitude=amplitude)
            reference_step(amplitude=amplitude)
            assert_parameters(engine, list(reference.parameters()))
            assert engine.optimizer.loss_scale == expected_scale

        before_overflow = parameters(engine)
        train_step(engine, overflow=True)
        assert engine.optimizer.overflow
        assert engine.optimizer.loss_scale == 8
        assert_parameters(engine, before_overflow, exact=True)
        assert engine.skipped_steps == 1
        saved_scaler = scaler_state(engine)
        checkpoint = workspace / "checkpoint"
        engine.save_checkpoint(str(checkpoint), tag="after-overflow")

        train_step(engine)
        reference_step()
        assert_parameters(engine, list(reference.parameters()))
        assert not engine.optimizer.overflow
        expected_parameters = parameters(engine)
        expected_scaler = scaler_state(engine)
        # ZeRO-3 removes the base optimizer's param-group entries between steps,
        # so its ordinary state_dict() cannot map persistent state back to IDs.
        expected_optimizer = copy.deepcopy(list(engine.optimizer.optimizer.state.values()))

        restored = make_engine()
        loaded, _ = restored.load_checkpoint(str(checkpoint), tag="after-overflow")
        assert loaded is not None
        configure_deepspeed_engine_precision(restored, restored=True)
        assert scaler_state(restored) == saved_scaler
        assert_parameters(restored, before_overflow, exact=True)
        train_step(restored)
        assert_parameters(restored, expected_parameters, exact=True)
        assert scaler_state(restored) == expected_scaler
        actual_optimizer = list(restored.optimizer.optimizer.state.values())
        assert actual_optimizer
        torch.testing.assert_close(actual_optimizer, expected_optimizer, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def _run_trainer_worker(workspace: Path, stage: int) -> None:
    import copy
    import torch
    import torch.distributed as dist
    import deepspeed
    from transformers import TrainingArguments, TrainerCallback
    from accelerate.state import AcceleratorState
    from enactive.training.sft.vla_trainer import VLACoTrainer
    from enactive.training.sft.runtime_config import TrainerRuntimeConfig
    from enactive.training.sft.precision import configure_training_precision

    deepspeed.ops.__compatible_ops__["deepspeed_shm_comm"] = False

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(4, 2, bias=False)
            torch.nn.init.constant_(self.layer.weight, 0.125)
            self.overflow_next = False

        def forward(self, features):
            output = self.layer(features)
            assert output.dtype is torch.float16
            loss = output.float().square().mean()
            if self.overflow_next:
                loss = loss * float("inf")
                self.overflow_next = False
            return {"loss": loss}

    class Overflow(TrainerCallback):
        def on_step_begin(self, args, state, control, model=None, **kwargs):
            model.overflow_next = state.global_step == 1

    root = workspace
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(), rank=0, world_size=1)
    deepspeed.init_distributed("gloo", auto_mpi_discovery=False)

    def trainer(output):
        config = {
            "zero_optimization": {"stage": stage, "reduce_bucket_size": 64, "allgather_bucket_size": 64},
            "fp16": {"enabled": False, "initial_scale_power": 3, "loss_scale_window": 1, "hysteresis": 1},
            "bf16": {"enabled": False},
            "train_micro_batch_size_per_gpu": "auto",
            "train_batch_size": "auto",
            "gradient_accumulation_steps": "auto",
            "gradient_clipping": "auto",
            "zero_allow_untested_optimizer": True,
        }
        args = TrainingArguments(
            output_dir=str(output),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            max_steps=4,
            save_steps=2,
            report_to=[],
            disable_tqdm=True,
            deepspeed=config,
            learning_rate=0.01,
            max_grad_norm=0.3,
            dataloader_pin_memory=False,
        )
        precision = configure_training_precision(args, "fp16", "fp32", "fp32")
        model = Model()
        return VLACoTrainer(
            model=model,
            args=args,
            train_dataset=[{"features": torch.ones(4)} for _ in range(8)],
            trainer_runtime_config=TrainerRuntimeConfig(
                compute_precision=precision.compute_precision,
                parameter_precision="fp32",
                train_diagnostics_grad_coverage_steps=0,
            ),
            callbacks=[Overflow()],
        )

    first = trainer(root / "original")
    first.train()
    checkpoint = root / "original/checkpoint-2"
    # This optimizer-only fixture has no policy model/metadata writer. Supply
    # its committed precision explicitly; full model publication is tested by
    # the component/policy checkpoint suites.
    (checkpoint / "checkpoint_manifest.json").write_text(json.dumps({"runtime": {
        "artifact_stage": "training", "training_compute_precision": "fp16", "training_model_state_required": False, "training_parameter_precision": "fp32", "reduction_precision": "fp32",
        "parameter_precision": "fp32", "optimizer_precision": "fp32",
        "parameter_precision_overrides": {},
    }}))
    expected = copy.deepcopy(first.model.state_dict())
    expected_scheduler = copy.deepcopy(first.lr_scheduler.state_dict())
    expected_scaler = copy.deepcopy(
        first.accelerator.scaler.state_dict() if stage == 0 else vars(first.model_wrapped.optimizer.loss_scaler)
    )
    assert first.model_wrapped.skipped_steps == 1
    if stage == 0:
        assert (checkpoint / "scaler.pt").is_file()
    from enactive.core.checkpoint.schema import _validate_deepspeed_resume_state

    assert _validate_deepspeed_resume_state(checkpoint, global_step=2)
    AcceleratorState._reset_state(reset_partial_state=True)
    second = trainer(root / "resumed")
    second.train(resume_from_checkpoint=str(checkpoint))
    torch.testing.assert_close(second.model.state_dict(), expected, rtol=0, atol=0)
    assert second.lr_scheduler.state_dict() == expected_scheduler
    actual_scaler = (
        second.accelerator.scaler.state_dict() if stage == 0 else vars(second.model_wrapped.optimizer.loss_scaler)
    )
    assert actual_scaler == expected_scaler, (actual_scaler, expected_scaler)
    assert second.model_wrapped.skipped_steps == 1
    print("PASS actual Trainer stage", stage, "resume params/scaler/scheduler, overflow checkpoint", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    worker = _run_trainer_worker if sys.argv[3] == "trainer" else _run_worker
    worker(Path(sys.argv[1]), int(sys.argv[2]))
