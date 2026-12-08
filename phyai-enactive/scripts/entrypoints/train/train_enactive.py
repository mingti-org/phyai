# -*- coding: utf-8 -*-
"""Enactive unified training entry point.

The entry only parses config, builds the distributed process context, and calls
the unified training builder. Model-specific differences live in model/data
contracts, not in a second training dispatcher.
"""

import os
import sys
from datetime import timedelta

# Suppress the tokenizers fork warning before any heavy import.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.append(os.getcwd())

import torch
from accelerate import PartialState
from enactive.training.sft.train_builder import (
    TrainingContext,
    run_enactive_training,
)
from enactive.training.sft.batch_contract import resolve_training_batch_size
from enactive.training.sft.cli_config import (
    explicit_model_options,
    expand_yaml_config_args,
    training_argument_parser,
)
from enactive.training.sft.precision import (
    TrainingPrecision,
    configure_training_precision,
)
from enactive.training.sft.distributed_preflight import (
    assert_distributed_launch_consistency,
    launch_contract_digest,
)
from enactive.core.common.rank_logging import configure_training_process_logging


def resolve_model_parameter_dtype(precision: TrainingPrecision) -> torch.dtype:
    """Return the authoritative train/save parameter dtype."""

    return precision.parameter_dtype


def main():
    # 1. Parse the unified arg schema (model-agnostic; YAML configs expand to argv).
    parser = training_argument_parser()
    argv = expand_yaml_config_args(sys.argv[1:])
    launch_args, _ = parser.parse_known_args(argv)
    if launch_args.cuda_graph_prefix_length is not None:
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
        os.environ["NCCL_GRAPH_REGISTER"] = "0"
        os.environ["NCCL_LOCAL_REGISTER"] = "0"
    model_args, data_args, runtime_args, training_args = parser.parse_args_into_dataclasses(args=argv)
    requested_model = explicit_model_options(model_args, argv)

    launch_contract = assert_distributed_launch_consistency(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
        timeout_seconds=min(int(training_args.ddp_timeout), 300),
    )
    distributed_state = PartialState(
        timeout=timedelta(seconds=int(training_args.ddp_timeout)),
    )
    world_size = int(distributed_state.num_processes)
    resolve_training_batch_size(
        training_args,
        expected_global_batch_size=runtime_args.expected_global_batch_size,
        world_size=world_size,
    )

    from enactive.training.sft.deepspeed_config import configure_inline_deepspeed

    deepspeed_contract = configure_inline_deepspeed(training_args, runtime_args.accelerate_config_path)

    # 2. Build the process-level training context.
    precision = configure_training_precision(
        training_args,
        runtime_args.compute_precision,
        runtime_args.parameter_precision,
        runtime_args.optimizer_precision,
        parameter_precision_overrides=runtime_args.parameter_precision_overrides,
        requested_reduction=runtime_args.reduction_precision,
        requested_export=runtime_args.export_precision,
    )
    runtime_args.compute_precision = precision.compute_precision
    runtime_args.parameter_precision = precision.parameter_precision
    runtime_args.optimizer_precision = precision.optimizer_precision
    runtime_args.reduction_precision = precision.reduction_precision
    runtime_args.export_precision = precision.export_precision
    torch_dtype = resolve_model_parameter_dtype(precision)

    rank = int(distributed_state.process_index)
    configure_training_process_logging(rank)
    if rank == 0:
        print(
            "[train_enactive] "
            f"compute_precision={precision.compute_precision} "
            f"compute_dtype={precision.compute_dtype} "
            f"parameter_precision={precision.parameter_precision} "
            f"parameter_dtype={torch_dtype} "
            f"optimizer_precision={precision.optimizer_precision} "
            f"optimizer_dtype={precision.optimizer_dtype} "
            f"accelerate_mixed_precision={precision.accelerator_mixed_precision}",
            flush=True,
        )
        print(
            "[train_enactive] "
            f"distributed_launch_contract={launch_contract_digest(launch_contract)[:16]}",
            flush=True,
        )
    ctx = TrainingContext(
        torch_dtype=torch_dtype,
        compute_dtype=precision.compute_dtype,
        compute_precision=precision.compute_precision,
        world_size=world_size,
        rank=rank,
        is_main_process=(rank == 0),
        optimizer_precision=precision.optimizer_precision,
        optimizer_dtype=precision.optimizer_dtype,
    )

    # 3. Build and run the concrete trainer.
    run_enactive_training(
        model_args=model_args,
        requested_model=requested_model,
        data_args=data_args,
        runtime_args=runtime_args,
        training_args=training_args,
        ctx=ctx,
        deepspeed_contract=deepspeed_contract,
        precision=precision,
    )


if __name__ == "__main__":
    main()
