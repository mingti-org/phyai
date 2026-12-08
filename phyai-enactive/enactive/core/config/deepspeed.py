"""The project's inline Accelerate/DeepSpeed schema (no second config file)."""

ZERO_FIELDS = ("overlap_comm", "reduce_bucket_size", "allgather_bucket_size", "contiguous_gradients")
RUNTIME_FIELDS = ("gradient_accumulation_steps", "gradient_clipping", "train_batch_size",
                  "train_micro_batch_size_per_gpu")
NATIVE_FIELDS = ("zero_stage", "offload_optimizer_device", "offload_param_device", "zero3_init_flag")
REQUIRED_FIELDS = set(ZERO_FIELDS + RUNTIME_FIELDS + NATIVE_FIELDS) | {"timers"}
SUPPORTED_FIELDS = REQUIRED_FIELDS | {"deepspeed_multinode_launcher"}


def validate_inline_deepspeed(config, *, source: bool = False) -> None:
    """Reject misspellings and ownership conflicts before constructing a model."""
    if not isinstance(config, dict):
        raise ValueError("accelerate.deepspeed_config must be an inline mapping")
    if source:
        for key in RUNTIME_FIELDS:
            if key in config:
                raise ValueError(f"Remove accelerate.deepspeed_config.{key}. training runtime owns {key}")
    unknown = set(config) - SUPPORTED_FIELDS
    required = REQUIRED_FIELDS - set(RUNTIME_FIELDS) if source else REQUIRED_FIELDS
    missing = required - set(config)
    if unknown or missing:
        raise ValueError(f"accelerate.deepspeed_config unsupported fields={sorted(unknown, key=str)}, "
                         f"missing fields={sorted(missing)}; use scripts/configs/runtime/accelerate templates")
    timers = config["timers"]
    if not isinstance(timers, dict) or set(timers) != {"throughput"}:
        raise ValueError("deepspeed_config.timers must contain only throughput")
    throughput = timers["throughput"]
    if (not isinstance(throughput, dict) or set(throughput) != {"enabled"}
            or type(throughput["enabled"]) is not bool):
        raise ValueError("deepspeed_config.timers.throughput requires the boolean enabled field")
    if not source:
        for key in RUNTIME_FIELDS:
            if config[key] != "auto":
                raise ValueError(f"deepspeed_config.{key} must be 'auto'; training runtime owns {key}")
    for key in ("overlap_comm", "contiguous_gradients", "zero3_init_flag"):
        if type(config[key]) is not bool:
            raise ValueError(f"deepspeed_config.{key} must be a YAML boolean")
    for key in ("reduce_bucket_size", "allgather_bucket_size"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"deepspeed_config.{key} must be a positive integer (elements)")
    if type(config["zero_stage"]) is not int or config["zero_stage"] not in (1, 2, 3):
        raise ValueError("inline deepspeed_config.zero_stage must be 1, 2, or 3")
    for key in ("offload_optimizer_device", "offload_param_device"):
        if config[key] not in ("none", "cpu"):
            raise ValueError(f"deepspeed_config.{key}: supported devices are none and cpu")
    if config["zero_stage"] != 3 and (config["zero3_init_flag"] or config["offload_param_device"] != "none"):
        raise ValueError("zero3_init_flag and parameter offload require ZeRO stage 3")
    if "deepspeed_multinode_launcher" in config and config["deepspeed_multinode_launcher"] not in (
        "standard", "pdsh", "openmpi", "mvapich", "slurm", "nossh",
    ):
        raise ValueError("unsupported deepspeed_multinode_launcher")
