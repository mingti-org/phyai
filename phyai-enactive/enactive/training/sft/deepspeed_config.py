"""Complete the native plugin from the selected Accelerate YAML, before Trainer.

Trainer still owns batch, clipping, precision, optimizer and scheduler. Updating
the existing plugin preserves Accelerate's native launch metadata and aliases.
"""

import copy
import json
import os
from pathlib import Path

from transformers import TrainerCallback

from enactive.core.config.accelerate_materialization import materialize_accelerate_config_for_model
from enactive.core.config.deepspeed import NATIVE_FIELDS, RUNTIME_FIELDS, ZERO_FIELDS, validate_inline_deepspeed
from enactive.core.config.yaml_io import read_yaml_mapping


def configure_inline_deepspeed(training_args, config_path, *, resolve_runtime=False):
    plugin = getattr(training_args, "deepspeed_plugin", None)
    if not config_path:
        if plugin is not None:
            raise ValueError("DeepSpeed training requires --accelerate_config_path (the launcher's same YAML)")
        return None
    path = Path(config_path).resolve(strict=True)
    config = materialize_accelerate_config_for_model(read_yaml_mapping(path), None)
    if config.get("distributed_type") != "DEEPSPEED":
        if plugin is not None:
            raise ValueError("DeepSpeed plugin conflicts with the selected non-DeepSpeed Accelerate YAML")
        return None
    inline = config.get("deepspeed_config")
    validate_inline_deepspeed(inline)
    if plugin is None:
        raise ValueError("DEEPSPEED YAML requires launching with accelerate --config_file and the same --accelerate_config_path")
    if getattr(training_args, "deepspeed", None) is not None or os.environ.get("ACCELERATE_DEEPSPEED_CONFIG_FILE", "none") != "none":
        raise ValueError("External DeepSpeed config conflicts with the project's single Accelerate YAML")
    for key in NATIVE_FIELDS:
        actual = getattr(plugin, key)
        if actual != inline[key]:
            raise ValueError(f"DeepSpeed launcher/YAML mismatch: {key} declared={inline[key]!r}, native={actual!r}")
    ds = plugin.deepspeed_config
    if ds is not plugin.hf_ds_config.config:
        raise ValueError("DeepSpeed plugin config aliases diverged before Trainer initialization")
    expected_runtime = {
        "train_micro_batch_size_per_gpu": training_args.per_device_train_batch_size,
        "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
        "gradient_clipping": training_args.max_grad_norm,
        "train_batch_size": training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * training_args.world_size,
    }
    for key in RUNTIME_FIELDS:
        value = ds.get(key, "auto")
        if value != "auto" and value != expected_runtime[key]:
            raise ValueError(f"DeepSpeed launch/runtime mismatch: {key} native={value!r}, runtime={expected_runtime[key]!r}")
    if resolve_runtime:
        ds.update(expected_runtime)
    else:
        for key in RUNTIME_FIELDS:
            ds.setdefault(key, inline[key])
    # These native fields are NOT forwarded by Accelerate's inline launcher.
    # Keep all other native-plugin fields, including offload and precision.
    ds["zero_optimization"].update({key: inline[key] for key in ZERO_FIELDS})
    ds["timers"] = copy.deepcopy(inline["timers"])
    return {"accelerate_config_path": str(path), "declared": copy.deepcopy(inline),
            "runtime": expected_runtime}


def validate_engine(engine, contract):
    declared = contract["declared"]
    actual_zero = {key: getattr(engine, "zero_" + key)() for key in ZERO_FIELDS}
    actual_zero["stage"] = engine.zero_optimization_stage()
    expected_zero = {key: declared[key] for key in ZERO_FIELDS}
    expected_zero["stage"] = declared["zero_stage"]
    optimizer_values = {key: getattr(engine.optimizer, key, None) for key in ZERO_FIELDS}
    mismatches = [f"engine.{k}: {actual_zero[k]!r} != {v!r}" for k, v in expected_zero.items() if actual_zero[k] != v]
    for key, value in optimizer_values.items():
        # ZeRO-1/2 CPU offload forces contiguous buffers in native DeepSpeed.
        expected = declared[key]
        if (key == "contiguous_gradients" and declared["zero_stage"] in (1, 2)
                and declared["offload_optimizer_device"] == "cpu"):
            expected = True
        if (declared["zero_stage"] in (1, 2) or value is not None) and value != expected:
            mismatches.append(f"optimizer.{key}: {value!r} != {expected!r}")
    actual_runtime = {key: getattr(engine, key)() for key in RUNTIME_FIELDS}
    throughput_enabled = engine.tput_timer.config.enabled
    if throughput_enabled != declared["timers"]["throughput"]["enabled"]:
        mismatches.append(f"engine.timers.throughput.enabled: {throughput_enabled!r}")
    mismatches.extend(f"engine.{k}: {actual_runtime[k]!r} != {v!r}" for k, v in contract["runtime"].items() if actual_runtime[k] != v)
    for kind in ("optimizer", "param"):
        offload = getattr(engine, "zero_offload_" + kind)()
        device = getattr(offload.device, "value", offload.device) if offload is not None else "none"
        if device != declared[f"offload_{kind}_device"]:
            mismatches.append(f"engine.offload_{kind}: {device!r} != {declared[f'offload_{kind}_device']!r}")
    if mismatches:
        raise ValueError("DeepSpeed effective configuration mismatch: " + "; ".join(mismatches))
    return {"engine_zero": actual_zero, "optimizer_zero": optimizer_values, "engine_runtime": actual_runtime,
            "engine_timers": {"throughput": {"enabled": throughput_enabled}}}


class DeepSpeedConfigCallback(TrainerCallback):
    def __init__(self, trainer, contract, precision):
        self.trainer, self.contract, self.precision = trainer, contract, precision

    def on_train_begin(self, args, state, control, **kwargs):
        engine = self.trainer.accelerator.deepspeed_engine_wrapped.engine
        # A real configuration mismatch is a training error, not a log verdict.
        record = {**self.contract, **validate_engine(engine, self.contract)}
        resolved = self.trainer.accelerator.state.deepspeed_plugin.deepspeed_config
        if any(bool(getattr(engine, method)()) != bool(resolved.get(name, {}).get("enabled", False))
               for name, method in (("fp16", "fp16_enabled"), ("bf16", "bfloat16_enabled"))):
            raise ValueError("DeepSpeed effective precision conflicts with the training precision contract")
        rank = int(args.process_index)
        record.update(rank=rank, compute_precision=self.precision.compute_precision,
                      parameter_precision=self.precision.parameter_precision,
                      accelerator_mixed_precision=self.precision.accelerator_mixed_precision,
                      engine_fp16=engine.fp16_enabled(), engine_bf16=engine.bfloat16_enabled(),
                      parameter_dtypes=sorted({str(p.dtype) for p in engine.module.parameters()}),
                      resolved_deepspeed=self.trainer.accelerator.state.deepspeed_plugin.deepspeed_config)
        try:
            root = Path(args.output_dir) / "resolved_configs"
            root.mkdir(parents=True, exist_ok=True)
            (root / f"deepspeed-effective-rank{rank}.json").write_text(json.dumps(record, indent=2, default=str))
            print(f"[deepspeed-config] rank={rank} verified " + json.dumps({k: record[k] for k in ("engine_zero", "optimizer_zero", "engine_runtime", "engine_timers", "parameter_dtypes")}), flush=True)
        except (OSError, TypeError) as exc:
            print(f"[deepspeed-config] rank={rank} snapshot unavailable: {exc}", flush=True)
