"""Capture a fixed-shape forward and backward within the SFT Trainer."""

import gc
import logging
from contextlib import contextmanager
from functools import partial

import torch
from torch.distributed.fsdp import FullyShardedDataParallel, ShardingStrategy
from transformers import BatchFeature

logger = logging.getLogger(__name__)


def _static_copy(value):
    if isinstance(value, torch.Tensor) and value.is_cuda:
        return value.detach().clone()
    if isinstance(value, (BatchFeature, dict)):
        return type(value)({key: _static_copy(item) for key, item in value.items()})
    if value is None or isinstance(value, (bool, float, int, str)):
        return value
    raise TypeError(f"Unsupported CUDA Graph training input: {type(value).__name__}")


def _stage(destination, source, name="batch"):
    if isinstance(destination, torch.Tensor):
        if (
            not isinstance(source, torch.Tensor)
            or destination.shape != source.shape
            or destination.device != source.device
            or destination.dtype != source.dtype
        ):
            raise ValueError(f"CUDA Graph training tensor signature changed at {name}")
        destination.copy_(source)
    elif isinstance(destination, (BatchFeature, dict)):
        if not isinstance(source, (BatchFeature, dict)) or destination.keys() != source.keys():
            raise ValueError(f"CUDA Graph training mapping signature changed at {name}")
        for key in destination:
            _stage(destination[key], source[key], f"{name}.{key}")
    elif type(destination) is not type(source) or destination != source:
        raise ValueError(f"CUDA Graph training static input changed at {name}")


class CudaGraphTrainingStep:
    """Replay the model and backward while the Trainer owns optimizer updates."""

    def __init__(self, trainer, model, prefix_length, *, admission_group: torch.distributed.ProcessGroup):
        if not isinstance(model, FullyShardedDataParallel):
            raise ValueError("CUDA Graph training currently requires FSDP1")
        if not torch.__version__.startswith("2.8."):
            raise ValueError("CUDA Graph training is validated with PyTorch 2.8")
        precision = trainer._resolved_training_precision
        if precision.compute_precision != "bf16":
            raise ValueError("CUDA Graph training requires BF16 compute")
        if not callable(getattr(trainer.model, "cuda_graph_training_input_preparer", None)):
            raise ValueError("This model does not provide fixed-shape CUDA Graph training inputs")
        self.model = model
        self.prepare_payload = trainer.model.cuda_graph_training_input_preparer(prefix_length)
        self.use_autocast = precision.accelerator_mixed_precision == "bf16"
        self.fsdp_modules = [module for module in model.modules() if isinstance(module, FullyShardedDataParallel)]
        self.stream = torch.cuda.Stream()
        self.warm_steps = 0
        self.graph = None
        self.static_payload = None
        self.outputs = None
        self.gradients = ()
        self.stream_aliases = []
        self.limit_all_gathers = []
        self.checkpoint_functions = []
        for module in self.fsdp_modules:
            if module.sharding_strategy not in (ShardingStrategy.SHARD_GRAD_OP, ShardingStrategy.FULL_SHARD):
                raise ValueError("CUDA Graph training requires single-group FSDP1 sharding")
            if module.cpu_offload.offload_params:
                raise ValueError("CUDA Graph training requires device-resident shards")
        for module in model.modules():
            if (isinstance(module, torch.nn.Dropout) and module.p) or any(
                isinstance(rate, (int, float)) and rate
                for rate in (getattr(module, "attention_dropout", None), getattr(module, "dropout", None))
            ):
                raise ValueError("CUDA Graph training requires deterministic checkpointed blocks")
        self.admission_group = admission_group
        for module in self.fsdp_modules:
            self.limit_all_gathers.append((module, module.limit_all_gathers))
            module.limit_all_gathers = False
        for module in model.modules():
            function = getattr(module, "_gradient_checkpointing_func", None)
            if isinstance(function, partial) and getattr(module, "gradient_checkpointing", False):
                self.checkpoint_functions.append((module, function))
                module._gradient_checkpointing_func = partial(function, preserve_rng_state=False)

    @contextmanager
    def _admit(self, phase):
        error = None
        try:
            yield
        except Exception as exc:
            error = exc
        failed = torch.tensor(int(error is not None), dtype=torch.int32, device="cpu")
        torch.distributed.all_reduce(failed, group=self.admission_group)
        if error is not None:
            raise error
        if failed.item():
            raise RuntimeError(f"CUDA Graph training {phase} failed on another rank")

    @contextmanager
    def _capture_full_shard_on_one_stream(self):
        """Keep FULL_SHARD intermediates on one allocator stream during capture."""
        original = []
        try:
            for module in self.fsdp_modules:
                if module.sharding_strategy is not ShardingStrategy.FULL_SHARD:
                    continue
                for name in ("_unshard_stream", "_pre_unshard_stream", "_post_backward_stream", "backward_prefetch"):
                    original.append((module, name, getattr(module, name)))
                    setattr(module, name, None if name == "backward_prefetch" else self.stream)
            yield
        finally:
            for module, name, value in reversed(original):
                setattr(module, name, value)

    def _forward_backward(self, trainer, payload, prepared, *, warmup):
        diagnostics = trainer._training_diagnostics
        if warmup:
            diagnostics.begin_forward_capture(global_step=int(trainer.state.global_step))
        with trainer.compute_loss_context_manager(), torch.autocast(
            "cuda", torch.bfloat16, enabled=self.use_autocast, cache_enabled=False
        ):
            outputs = self.model(**payload)
            loss = trainer._resolve_total_loss(outputs, prepared)
        if warmup:
            diagnostics.prepare_grad_coverage_hooks(self.model)
        trainer.accelerator.backward(loss)
        return outputs, loss.detach()

    def run(self, trainer, inputs):
        self.model.train()
        optimizer_train = getattr(trainer.optimizer, "train", None)
        if callable(optimizer_train):
            optimizer_train()
        with self._admit("input preparation"):
            prepared = trainer._prepare_inputs(inputs)
            payload = self.prepare_payload(trainer._model_inputs(prepared))
            if self.graph is not None:
                _stage(self.static_payload, payload)
        current_stream = torch.cuda.current_stream()
        diagnostics = trainer._training_diagnostics
        if self.warm_steps < 5 or (diagnostics.enabled and diagnostics.call_idx < diagnostics.grad_coverage_steps):
            self.stream.wait_stream(current_stream)
            with torch.cuda.stream(self.stream):
                outputs, loss = self._forward_backward(trainer, payload, prepared, warmup=True)
            current_stream.wait_stream(self.stream)
            self.warm_steps += 1
            return prepared, outputs, loss

        first_replay = self.graph is None
        if first_replay:
            self._capture(trainer, payload, prepared, current_stream)
        else:
            for parameter, gradient in self.gradients:
                parameter.grad = gradient
        self.graph.replay()
        if first_replay:
            torch.cuda.synchronize()
            if trainer.accelerator.is_main_process:
                print("[train] CUDA Graph forward/backward replay ready", flush=True)
        outputs, loss = self.outputs
        return prepared, outputs, loss.clone()

    def _capture(self, trainer, payload, prepared, current_stream):
        with self._admit("capture setup"):
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            self.static_payload = _static_copy(payload)
            torch.cuda.synchronize()
            for module in self.fsdp_modules:
                if module._all_reduce_stream != module._default_stream:
                    raise RuntimeError("Expected the non-hybrid FSDP compute stream alias")
        torch.distributed.barrier()
        for module in self.fsdp_modules:
            self.stream_aliases.append((module, module._all_reduce_stream))
            module._all_reduce_stream = self.stream
        self.stream.wait_stream(current_stream)
        with (
            self._admit("forward and backward capture"),
            self._capture_full_shard_on_one_stream(),
            torch.cuda.stream(self.stream),
        ):
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            try:
                self.outputs = self._forward_backward(trainer, self.static_payload, prepared, warmup=False)
            except BaseException:
                try:
                    graph.capture_end()
                except RuntimeError:
                    logger.debug("CUDA Graph capture could not be finalized", exc_info=True)
                raise
            else:
                graph.capture_end()
        self.graph = graph
        current_stream.wait_stream(self.stream)
        self.gradients = tuple(
            (parameter, parameter.grad) for parameter in self.model.parameters() if parameter.grad is not None
        )
        torch.distributed.barrier()

    def close(self):
        try:
            if self.graph is not None:
                torch.cuda.synchronize()
                self.graph.reset()
        finally:
            self.graph = self.static_payload = self.outputs = None
            self.gradients = ()
            for module, stream in self.stream_aliases:
                module._all_reduce_stream = stream
            for module, value in self.limit_all_gathers:
                module.limit_all_gathers = value
            for module, function in self.checkpoint_functions:
                module._gradient_checkpointing_func = function
