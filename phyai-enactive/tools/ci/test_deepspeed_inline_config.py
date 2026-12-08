import copy
from enum import Enum
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from enactive.core.config.accelerate_materialization import (
    materialize_accelerate_config_for_model,
    validate_source_accelerate_config,
)
from enactive.core.config.deepspeed import RUNTIME_FIELDS, ZERO_FIELDS, validate_inline_deepspeed
from enactive.training.sft.deepspeed_config import DeepSpeedConfigCallback, configure_inline_deepspeed, validate_engine


ROOT = Path(__file__).resolve().parents[2]
requires_deepspeed = pytest.mark.skipif(
    importlib.util.find_spec("deepspeed") is None,
    reason="native DeepSpeed contracts require the optional train dependency group",
)


def preset():
    return yaml.safe_load((ROOT / "scripts/configs/runtime/accelerate/ds_zero2_g4.yaml").read_text())


def args_and_plugin(config):
    inline = config["deepspeed_config"]
    ds = {"zero_optimization": {"stage": inline["zero_stage"],
                                "offload_optimizer": {"device": inline["offload_optimizer_device"]},
                                "offload_param": {"device": inline["offload_param_device"]}},
          "gradient_accumulation_steps": 8, "train_batch_size": "auto", "gradient_clipping": "auto",
          "train_micro_batch_size_per_gpu": "auto",
          "bf16": {"enabled": False}, "fp16": {"enabled": False}, "steps_per_print": float("inf")}
    plugin = SimpleNamespace(**{k: inline[k] for k in ("zero_stage", "zero3_init_flag", "offload_optimizer_device", "offload_param_device")},
                             deepspeed_config=ds, hf_ds_config=SimpleNamespace(config=ds))
    return SimpleNamespace(deepspeed_plugin=plugin, deepspeed=None, per_device_train_batch_size=4,
                           gradient_accumulation_steps=8, max_grad_norm=5., world_size=4)


def configure(tmp_path, config, args=None, *, resolve_runtime=False):
    path = tmp_path / "accelerate.yaml"
    path.write_text(yaml.safe_dump(config))
    args = args or args_and_plugin(config)
    return args, configure_inline_deepspeed(args, path, resolve_runtime=resolve_runtime)


@pytest.mark.parametrize("path", sorted((ROOT / "scripts/configs/runtime/accelerate").glob("ds_*.yaml")))
def test_every_project_deepspeed_template_is_valid_and_values_unchanged(path):
    source = yaml.safe_load(path.read_text())
    validate_source_accelerate_config(source)
    resolved = materialize_accelerate_config_for_model(source, None)
    inline = resolved["deepspeed_config"]
    validate_inline_deepspeed(inline)
    assert inline == {**source["deepspeed_config"], **dict.fromkeys(RUNTIME_FIELDS, "auto")}
    assert set(RUNTIME_FIELDS).isdisjoint(source["deepspeed_config"])


@pytest.mark.parametrize("overlap,bucket,offload", [(False, 50000000, "none"), (True, 200000000, "none"), (False, 100000000, "cpu")])
def test_injected_fields_preserve_native_aliases_precision_and_offload(tmp_path, overlap, bucket, offload):
    config = preset()
    config["deepspeed_config"].update(overlap_comm=overlap, reduce_bucket_size=bucket,
                                    allgather_bucket_size=bucket, offload_optimizer_device=offload)
    args = args_and_plugin(config)
    original = args.deepspeed_plugin.deepspeed_config
    before = copy.deepcopy(original)
    args, contract = configure(tmp_path, config, args)
    assert args.deepspeed_plugin.deepspeed_config is original is args.deepspeed_plugin.hf_ds_config.config
    after = copy.deepcopy(original)
    assert {key: after["zero_optimization"].pop(key) for key in ZERO_FIELDS} == {key: config["deepspeed_config"][key] for key in ZERO_FIELDS}
    assert after.pop("timers") == {"throughput": {"enabled": False}}
    assert after == before
    assert contract["runtime"]["train_batch_size"] == 128


@pytest.mark.parametrize("key,value", [("overlap_com", True), ("deepspeed_config_file", "ds.json"),
    ("overlap_comm", "true"), ("reduce_bucket_size", -1), ("reduce_bucket_size", True),
    ("allgather_bucket_size", 1.5), ("train_batch_size", 128), ("zero_stage", 8),
    ("offload_optimizer_device", "nvme"), ("zero3_init_flag", True),
    ("timers", {}), ("timers", {"throughput": {"enabled": "false"}}),
    ("timers", {"throughput": {"enabled": False, "synchronised": False}})])
def test_bad_inline_configs_fail_before_plugin_mutation(tmp_path, key, value):
    config = preset()
    args = args_and_plugin(config)
    original = copy.deepcopy(args.deepspeed_plugin.deepspeed_config)
    config["deepspeed_config"][key] = value
    with pytest.raises(ValueError):
        configure(tmp_path, config, args)
    assert args.deepspeed_plugin.deepspeed_config == original


def test_missing_field_and_missing_path_fail(tmp_path):
    config = preset()
    args = args_and_plugin(config)
    with pytest.raises(ValueError, match="accelerate_config_path"):
        configure_inline_deepspeed(args, None)
    del config["deepspeed_config"]["contiguous_gradients"]
    with pytest.raises(ValueError, match="missing fields"):
        configure(tmp_path, config, args)


def test_bridge_supplies_missing_runtime_placeholders(tmp_path):
    config = preset()
    args = args_and_plugin(config)
    args.deepspeed_plugin.deepspeed_config.pop("train_micro_batch_size_per_gpu")
    configure(tmp_path, config, args)
    assert args.deepspeed_plugin.deepspeed_config["train_micro_batch_size_per_gpu"] == "auto"


@requires_deepspeed
def test_manual_accelerator_bridge_uses_runtime_batch_and_clipping(tmp_path, monkeypatch):
    from accelerate.utils import DeepSpeedPlugin

    monkeypatch.delenv("ACCELERATE_DEEPSPEED_CONFIG_FILE", raising=False)
    config = preset()
    args = args_and_plugin(config)
    args.deepspeed_plugin = DeepSpeedPlugin(
        zero_stage=2, zero3_init_flag=False, offload_optimizer_device="none", offload_param_device="none",
        gradient_accumulation_steps=8, gradient_clipping="auto",
    )
    native_config = args.deepspeed_plugin.deepspeed_config

    _, contract = configure(tmp_path, config, args, resolve_runtime=True)

    assert native_config is args.deepspeed_plugin.hf_ds_config.config
    assert {key: native_config[key] for key in RUNTIME_FIELDS} == {
        "gradient_accumulation_steps": 8,
        "gradient_clipping": 5.0,
        "train_batch_size": 128,
        "train_micro_batch_size_per_gpu": 4,
    } == contract["runtime"]


@pytest.mark.parametrize("field,value", [("zero_stage", 3), ("offload_optimizer_device", "cpu"), ("zero3_init_flag", True)])
def test_launcher_conflict_fails(tmp_path, field, value):
    config = preset()
    args = args_and_plugin(config)
    setattr(args.deepspeed_plugin, field, value)
    with pytest.raises(ValueError, match="launcher/YAML mismatch"):
        configure(tmp_path, config, args)


def test_runtime_and_external_config_conflicts(tmp_path, monkeypatch):
    config = preset()
    args = args_and_plugin(config)
    args.deepspeed_plugin.deepspeed_config["gradient_accumulation_steps"] = 2
    with pytest.raises(ValueError, match="launch/runtime mismatch"):
        configure(tmp_path, config, args)
    monkeypatch.setenv("ACCELERATE_DEEPSPEED_CONFIG_FILE", "/other.json")
    with pytest.raises(ValueError, match="External DeepSpeed"):
        configure(tmp_path, config)


def test_non_deepspeed_unchanged_and_wrong_launcher_rejected(tmp_path):
    args = SimpleNamespace(deepspeed_plugin=None)
    assert configure_inline_deepspeed(args, None) is None
    assert configure(tmp_path, {"distributed_type": "MULTI_GPU"}, args)[1] is None
    with pytest.raises(ValueError, match="requires launching"):
        configure(tmp_path, preset(), args)


def fake_engine(contract):
    inline = contract["declared"]
    class Device(str, Enum):
        none = "none"
    engine = SimpleNamespace(optimizer=SimpleNamespace(**{k: inline[k] for k in ZERO_FIELDS}),
                             tput_timer=SimpleNamespace(config=SimpleNamespace(enabled=inline["timers"]["throughput"]["enabled"])),
                             zero_optimization_stage=lambda: inline["zero_stage"],
                             zero_offload_optimizer=lambda: SimpleNamespace(device=Device.none), zero_offload_param=lambda: None)
    for key in ZERO_FIELDS:
        setattr(engine, "zero_" + key, lambda key=key: inline[key])
    for key, value in contract["runtime"].items():
        setattr(engine, key, lambda value=value: value)
    return engine


def test_engine_and_optimizer_must_both_match(tmp_path):
    _, contract = configure(tmp_path, preset())
    engine = fake_engine(contract)
    assert validate_engine(engine, contract)["engine_runtime"]["train_batch_size"] == 128
    engine.optimizer.reduce_bucket_size = 500000000
    with pytest.raises(ValueError, match="optimizer.reduce_bucket_size"):
        validate_engine(engine, contract)
    engine = fake_engine(contract)
    engine.zero_overlap_comm = lambda: True
    with pytest.raises(ValueError, match="engine.overlap_comm"):
        validate_engine(engine, contract)


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_cpu_offload_contiguous_buffers_follow_the_native_zero_stage(tmp_path, stage):
    config = preset()
    config["deepspeed_config"].update(zero_stage=stage, offload_optimizer_device="cpu",
                                    contiguous_gradients=False)
    _, contract = configure(tmp_path, config)
    engine = fake_engine(contract)
    engine.zero_offload_optimizer = lambda: SimpleNamespace(device="cpu")
    # Native ZeRO-1/2 forces contiguous CPU-offload buffers; ZeRO-3
    # retains the configured value (stage_1_and_2.py vs stage3.py).
    engine.optimizer.contiguous_gradients = stage in (1, 2)
    assert validate_engine(engine, contract)["optimizer_zero"]["contiguous_gradients"] is (stage in (1, 2))
    engine.optimizer.contiguous_gradients = not engine.optimizer.contiguous_gradients
    with pytest.raises(ValueError, match="optimizer.contiguous_gradients"):
        validate_engine(engine, contract)


@pytest.mark.parametrize("overlap,bucket,offload", [(False, 50000000, "none"), (True, 200000000, "none"), (False, 100000000, "cpu")])
@requires_deepspeed
def test_native_plugin_and_transformers_resolution_keep_injected_fields(tmp_path, monkeypatch, overlap, bucket, offload):
    # No engine, GPU, model weights or data. Exercise the installed native config classes.
    from accelerate.utils import DeepSpeedPlugin
    from transformers.integrations.deepspeed import HfTrainerDeepSpeedConfig
    from transformers import TrainingArguments
    monkeypatch.delenv("ACCELERATE_DEEPSPEED_CONFIG_FILE", raising=False)
    monkeypatch.setenv("ACCELERATE_CONFIG_DS_FIELDS", "zero_stage,gradient_accumulation_steps,offload_optimizer_device,offload_param_device")
    config = preset()
    config["deepspeed_config"].update(overlap_comm=overlap, reduce_bucket_size=bucket,
                                    allgather_bucket_size=bucket, offload_optimizer_device=offload)
    plugin = DeepSpeedPlugin(zero_stage=2, gradient_accumulation_steps=8, gradient_clipping="auto",
                            offload_optimizer_device=offload, offload_param_device="none", zero3_init_flag=False)
    plugin.set_mixed_precision("no")
    args = args_and_plugin(config)
    args.deepspeed_plugin = plugin
    configure(tmp_path, config, args)
    hf_config = HfTrainerDeepSpeedConfig(plugin.hf_ds_config.config)
    training = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none",
                                 per_device_train_batch_size=4, gradient_accumulation_steps=8, max_grad_norm=5.)
    hf_config.trainer_config_process(training)
    assert not hf_config.mismatches
    assert hf_config.config["zero_optimization"]["reduce_bucket_size"] == bucket
    assert hf_config.config["zero_optimization"]["overlap_comm"] is overlap
    assert hf_config.config["zero_optimization"]["offload_optimizer"]["device"] == offload
    assert hf_config.config["bf16"]["enabled"] is False
    assert hf_config.config["gradient_accumulation_steps"] == 8
    from deepspeed.utils.config import get_timers_config
    assert get_timers_config(hf_config.config).enabled is False


@requires_deepspeed
def test_disabled_native_throughput_timer_never_synchronizes(monkeypatch):
    from deepspeed.utils.config import get_timers_config
    from deepspeed.utils import timer
    def forbidden():
        raise AssertionError("disabled throughput timer accessed an accelerator")
    monkeypatch.setattr(timer, "get_accelerator", forbidden)
    throughput = timer.ThroughputTimer(get_timers_config({"timers": {"throughput": {"enabled": False}}}), 128)
    throughput.global_step_count = 10
    for _ in range(8):
        throughput.start()
        throughput.stop(global_step=True)
    assert throughput.total_elapsed_time == 0


def test_engine_timer_mismatch_is_not_hidden_by_declared_config(tmp_path):
    _, contract = configure(tmp_path, preset())
    engine = fake_engine(contract)
    engine.tput_timer.config.enabled = True
    with pytest.raises(ValueError, match="timers.throughput.enabled"):
        validate_engine(engine, contract)


def test_common_launcher_and_profile_share_explicit_yaml_argument():
    from enactive.training.sft.args import TrainingRuntimeArguments
    from enactive.training.sft.cli_config import expand_yaml_config_args
    from transformers import HfArgumentParser
    argv = ["--accelerate_config_path", "/selected/accelerate.yaml"]
    parsed, = HfArgumentParser(TrainingRuntimeArguments).parse_args_into_dataclasses(expand_yaml_config_args(argv))
    assert parsed.accelerate_config_path == argv[1]
    shell = (ROOT / "scripts/entrypoints/train/train_enactive.sh").read_text()
    assert '--config_file "$ACCELERATE_CONFIG"' in shell
    assert '--accelerate_config_path "$ACCELERATE_CONFIG"' in shell


@pytest.mark.parametrize("rank", range(4))
def test_actual_snapshot_per_rank_and_precision_contract(tmp_path, rank):
    import json
    import torch
    _, contract = configure(tmp_path, preset())
    engine = fake_engine(contract)
    engine.fp16_enabled = engine.bfloat16_enabled = lambda: False
    engine.module = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
    trainer = SimpleNamespace(accelerator=SimpleNamespace(
        deepspeed_engine_wrapped=SimpleNamespace(engine=engine),
        state=SimpleNamespace(deepspeed_plugin=SimpleNamespace(deepspeed_config={}))))
    precision = SimpleNamespace(compute_precision="bf16", parameter_precision="bf16", accelerator_mixed_precision="no")
    callback = DeepSpeedConfigCallback(trainer, contract, precision)
    args = SimpleNamespace(output_dir=str(tmp_path), process_index=rank)
    callback.on_train_begin(args, None, None)
    record = json.loads((tmp_path / f"resolved_configs/deepspeed-effective-rank{rank}.json").read_text())
    assert record["rank"] == rank and record["parameter_dtypes"] == ["torch.bfloat16"]
    assert record["engine_bf16"] is False
    engine.bfloat16_enabled = lambda: True
    with pytest.raises(ValueError, match="precision conflicts"):
        callback.on_train_begin(args, None, None)


@pytest.mark.parametrize("mixed", ["no", "fp16", "bf16", "fp8"])
def test_engine_precision_check_follows_native_plugin_flags(tmp_path, mixed):
    import torch
    from accelerate.utils import DeepSpeedPlugin

    # Check the native flag mapping only, without FP8 kernels or a GPU engine.
    plugin = DeepSpeedPlugin(zero_stage=2, zero3_init_flag=False)
    plugin.set_mixed_precision(mixed)
    _, contract = configure(tmp_path, preset())
    engine = fake_engine(contract)
    engine.fp16_enabled = lambda: plugin.deepspeed_config["fp16"]["enabled"]
    engine.bfloat16_enabled = lambda: plugin.deepspeed_config["bf16"]["enabled"]
    engine.module = torch.nn.Linear(2, 2)
    trainer = SimpleNamespace(accelerator=SimpleNamespace(
        deepspeed_engine_wrapped=SimpleNamespace(engine=engine),
        state=SimpleNamespace(deepspeed_plugin=plugin)))
    precision = SimpleNamespace(accelerator_mixed_precision=mixed,
                                compute_precision="fp32" if mixed == "no" else mixed,
                                parameter_precision="fp32")
    callback = DeepSpeedConfigCallback(trainer, contract, precision)
    args = SimpleNamespace(output_dir=str(tmp_path), process_index=0)
    callback.on_train_begin(args, None, None)
    native_bf16 = engine.bfloat16_enabled()
    engine.bfloat16_enabled = lambda: not native_bf16
    with pytest.raises(ValueError, match="precision conflicts"):
        callback.on_train_begin(args, None, None)


@pytest.mark.parametrize("explicit_ga", [False, True])
def test_actual_launch_command_environment_and_accelerator_ga_parse(tmp_path, monkeypatch, explicit_ga):
    """Exercise YAML -> native CLI -> child env -> real Accelerator CPU parse.

    Intercept only process dispatch: no GPU, distributed group, model or data.
    The negative case preserves the startup regression, not a supported route.
    """
    import os
    import subprocess
    import sys
    from accelerate.commands import launch
    from accelerate.utils import launch as launch_utils

    path = tmp_path / "accelerate.yaml"
    path.write_text(yaml.safe_dump(materialize_accelerate_config_for_model(preset(), None)))
    argv = ["--config_file", str(path), "--num_processes", "4", "--main_process_port", "29999"]
    if explicit_ga:
        argv += ["--gradient_accumulation_steps", "8"]
    argv += ["scripts/entrypoints/train/train_enactive.py", "--accelerate_config_path", str(path)]
    captured = {}

    def intercept_dispatch(args):
        _, child_env = launch_utils.prepare_deepspeed_cmd_env(args)
        captured.update(child_env)

    monkeypatch.setattr(launch, "deepspeed_launcher", intercept_dispatch)
    monkeypatch.setattr(launch_utils, "is_port_in_use", lambda port: False)
    launch.launch_command(launch.launch_command_parser().parse_args(argv))
    assert captured["ACCELERATE_GRADIENT_ACCUMULATION_STEPS"] == ("8" if explicit_ga else "auto")
    assert captured["ACCELERATE_USE_DEEPSPEED"] == "true"
    # The failing int conversion is shared by CPU and DS Accelerator creation.
    # Exercise it without creating a DS engine or touching CUDA on this host.
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("ACCELERATE_", "RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_"))}
    env.update(ACCELERATE_GRADIENT_ACCUMULATION_STEPS=captured["ACCELERATE_GRADIENT_ACCUMULATION_STEPS"],
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    result = subprocess.run([sys.executable, "-c",
        "from accelerate import Accelerator; print(Accelerator(cpu=True).gradient_accumulation_steps)"],
        env=env, text=True, capture_output=True, timeout=30)
    if explicit_ga:
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "8"
    else:
        assert result.returncode != 0
        assert "invalid literal for int() with base 10: 'auto'" in result.stderr


@pytest.mark.parametrize("with_contract,main_process,mismatch", [
    (False, True, False), (True, True, False), (True, False, False), (True, True, True),
])
def test_engine_check_preserves_resume_export_and_completion_lifecycle(
    tmp_path, monkeypatch, with_contract, main_process, mismatch,
):
    import torch
    from enactive.training.sft import train_builder

    _, contract = configure(tmp_path, preset())
    engine = fake_engine(contract)
    engine.fp16_enabled = engine.bfloat16_enabled = lambda: False
    engine.module = torch.nn.Linear(2, 2)
    if mismatch:
        engine.optimizer.reduce_bucket_size += 1
    args = SimpleNamespace(seed=17, output_dir=str(tmp_path), process_index=0 if main_process else 8)
    precision = SimpleNamespace(compute_precision="fp32", parameter_precision="fp32", accelerator_mixed_precision="no")
    resumed, exports, finalized = [], [], []
    resume_path = str(tmp_path / "checkpoint-12")
    # The resume entry now reads the actual checkpoint's model contract before
    # dispatch. Keep this engine-only fixture a non-navigation checkpoint.
    import json
    checkpoint = Path(resume_path)
    checkpoint.mkdir()
    (checkpoint / "checkpoint_manifest.json").write_text(json.dumps({
        "schema": "checkpoint_manifest", "version": 1, "model_family": "conditioned",
        "metadata_file": "vla_metadata.json", "normalization_file": None,
        "runtime": {"artifact_stage": "training", "online_policy_contract": "manipulation"},
    }))
    callbacks = []

    class Trainer:
        state = SimpleNamespace(global_step=13)
        accelerator = SimpleNamespace(
            deepspeed_engine_wrapped=SimpleNamespace(engine=engine),
            state=SimpleNamespace(deepspeed_plugin=SimpleNamespace(deepspeed_config={})),
        )

        def add_callback(self, callback):
            callbacks.append(callback)

        def train(self, *, resume_from_checkpoint):
            resumed.append(resume_from_checkpoint)
            for callback in callbacks:
                callback.on_train_begin(args, self.state, None)

        def save_final_policy_model(self):
            exports.append("policy")

        def save_state(self):
            exports.append("trainer-state")

    monkeypatch.setattr(train_builder, "_resume_checkpoint", lambda _: resume_path)
    monkeypatch.setattr(train_builder, "build_enactive_trainer", lambda *a, init, requested_model: (Trainer(), lambda: exports.append("sidecars")))
    monkeypatch.setattr(train_builder, "finalize_training_output", lambda *a, **kw: finalized.append(kw["global_step"]))
    kwargs = dict(model_args=None, data_args=None, runtime_args=None, training_args=args,
                  ctx=SimpleNamespace(is_main_process=main_process),
                  deepspeed_contract=contract if with_contract else None, precision=precision)
    if mismatch:
        with pytest.raises(ValueError, match="optimizer.reduce_bucket_size"):
            train_builder.run_enactive_training(**kwargs)
        assert exports == [] and finalized == []
    else:
        train_builder.run_enactive_training(**kwargs)
        assert exports == ["policy", "trainer-state", "sidecars"]
        assert finalized == ([13] if main_process else [])
    assert resumed == [resume_path]
    assert len(callbacks) == int(with_contract)
