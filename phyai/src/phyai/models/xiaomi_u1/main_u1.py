"""Engine entry for the Xiaomi Robotics U1 ScanAR checkpoint."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import torch

from phyai.engine import Engine, Entry, EntryArgs
from phyai.engine_config import get_engine_config
from phyai.models.xiaomi_u1.configuration_u1 import U1Config
from phyai.models.xiaomi_u1.model_runner_u1 import U1ModelRunner
from phyai.models.xiaomi_u1.modeling_u1 import U1ForCausalLM
from phyai.models.xiaomi_u1.requests_u1 import U1GenerationRequest, U1GenerationResult
from phyai.models.xiaomi_u1.scheduler_u1 import U1Scheduler
from phyai.weights.loader import load_pretrained


@dataclass
class U1Args(EntryArgs):
    """Per-branch KV capacity includes the prompt and generated image blocks."""

    checkpoint_dir: str | Path
    capacity: int | None = None
    attention_backend: str = "flashinfer"


@Engine.register
class U1Entry(Entry):
    name: ClassVar[str] = "xiaomi_u1"
    args_cls: ClassVar[type[EntryArgs]] = U1Args

    def __init__(self) -> None:
        self.model: U1ForCausalLM | None = None
        self.scheduler: U1Scheduler | None = None

    def setup(self, args: U1Args) -> None:
        if self.scheduler is not None:
            raise RuntimeError("The U1 entry is already set up.")
        checkpoint = Path(args.checkpoint_dir)
        config = U1Config.from_json(checkpoint / "config.json")
        capacity = (
            config.max_position_embeddings if args.capacity is None else args.capacity
        )
        if not 0 < capacity <= config.max_position_embeddings:
            raise ValueError(
                "capacity must be positive and within the checkpoint context length"
            )
        engine = get_engine_config()
        model = U1ForCausalLM(
            config,
            dtype=engine.device.params_dtype,
            device=engine.device.target,
            attention_backend=args.attention_backend,
        ).eval()
        load_pretrained(model, checkpoint, strict=True)
        runner = U1ModelRunner(model, capacity=capacity)
        scheduler = U1Scheduler(runner)
        scheduler.setup()
        self.model = model
        self.scheduler = scheduler

    def step(self, request: U1GenerationRequest) -> U1GenerationResult:
        if self.scheduler is None:
            raise RuntimeError("Call U1 entry setup before generation.")
        return self.scheduler.step(request)

    def close(self) -> None:
        if self.scheduler is not None:
            self.scheduler.close()
        self.scheduler = None
        self.model = None

    def dump_targets(self) -> dict[str, torch.nn.Module]:
        return {"model": self.model} if self.model is not None else {}
