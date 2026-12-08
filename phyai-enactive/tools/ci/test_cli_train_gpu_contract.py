from __future__ import annotations

import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from transformers import HfArgumentParser

from cli.app import build_parser, run as run_cli
from cli.commands import sft as train_command
from cli.commands.sft import (
    _materialize_auto_batch,
    _persist_resolved_configs,
    _validate_multinode_cli_contract,
    _visible_cuda_count,
)
from cli.core.errors import CliError
from cli.core.gpu import GpuInfo
from cli.core.presets import PresetResolver
from enactive.core.config.accelerate_materialization import (
    materialize_accelerate_config_for_model,
    resolved_accelerate_configs_match,
    validate_source_accelerate_config,
)
from enactive.core.config.deepspeed import RUNTIME_FIELDS
from enactive.core.config.environment import expand_config_environment
from enactive.core.config.training_recipe import runtime_recipe
from enactive.core.config.validation import validate_config_bundle
from enactive.core.config.yaml_io import read_yaml_mapping
from enactive.training.sft.args import (
    CoTrainDataArguments,
    EnactiveTrainingArguments,
    ModelArguments,
    TrainingRuntimeArguments,
)
from enactive.training.sft.cli_config import expand_yaml_config_args, parse_training_options, validate_training_yaml_configs


REPO_ROOT = Path(__file__).resolve().parents[2]
TINY_INIT = REPO_ROOT / "enactive/evaluation/diagnostics/fixtures/smoke/checkpoint"
OFFLINE_RUNTIME = REPO_ROOT / "scripts/configs/runtime/rlt__offline_actor_critic.yaml"
RLT_POLICY = REPO_ROOT / "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml"


@pytest.mark.parametrize(("canonical", "legacy"), [
    (["train", "sft", "smoke-tiny", "smoke-tiny", "--init", str(TINY_INIT)],
     ["train", "smoke-tiny", "smoke-tiny", "--init", str(TINY_INIT)]),
    (["train", "rl", "run", "job.yaml"], ["rl", "train", "job.yaml"]),
    (["train", "rl", "plan", "job.yaml"], ["rl", "plan", "job.yaml"]),
    (["train", "bc-mc", "train", "job.yaml"], ["rl", "bc-mc", "train", "job.yaml"]),
    (["train", "actor-init", "train", "job.yaml"], ["rl", "actor-init", "train", "job.yaml"]),
])
def test_train_modes_route_legacy_invocations_to_the_same_handler(canonical, legacy):
    parser = build_parser()
    assert vars(parser.parse_args(canonical)) == vars(parser.parse_args(legacy))


def test_train_selects_the_runtime_from_repo_and_resolves_model_data_separately(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    status = run_cli([
        "train", "--repo", str(REPO_ROOT), "--config", "scripts/configs/runtime/smoke__cpu.yaml",
        "--model", "smoke-tiny", "--data", "smoke-tiny", "--init", str(TINY_INIT), "--gpus-per-node", "1",
        "--json", "--dry-run", "--output", str(tmp_path / "run"),
    ])
    captured = capsys.readouterr()
    assert status == 0, captured.err
    command = json.loads(captured.out)
    assert command["command"][-1].endswith("train_enactive.sh")
    assert command["env"]["MODEL_CONFIG_FILE"].endswith("enactive_tiny__smoke.yaml")
    assert command["env"]["DATASET_CONFIG_FILE"].endswith("smoke__tiny_navigation__h4.yaml")
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("legacy", [False, True], ids=["explicit-recipe", "legacy-bc-mc"])
def test_train_shows_only_options_supported_by_the_selected_recipe(tmp_path, capsys, legacy):
    path = tmp_path / "sft.yaml"
    if legacy:
        path.write_text("runtime: {bc_mc: {action_std: 0.002, output_activation: identity}}\n")
    else:
        path.write_bytes(OFFLINE_RUNTIME.read_bytes())
    for command, supported, unsupported in (
        (["train", "--config", str(path), *([] if legacy else ["--model", "pi05-rlt-actor-critic"])],
         "--features", "--gpus-per-node"),
        (["train", "prepare", "--runtime", str(path)], "--annotations", "--features"),
    ):
        with pytest.raises(SystemExit) as show:
            run_cli([*command, "--help"])
        assert show.value.code == 0
        help_text = capsys.readouterr().out
        assert supported in help_text and unsupported not in help_text and "--accelerate" not in help_text
        assert ("--model" in help_text) == (not legacy and supported == "--features")
        with pytest.raises(SystemExit) as invalid:
            run_cli([*command, unsupported, "1", "--dry-run"])
        assert invalid.value.code != 0 and unsupported in capsys.readouterr().err


@pytest.mark.parametrize("use_preset", [True, False], ids=["preset", "renamed-yaml"])
def test_offline_fit_forwards_the_selected_model_to_the_trainer(tmp_path, monkeypatch, use_preset):
    from enactive.training.rl import rlt_bc_mc

    monkeypatch.chdir(tmp_path)
    fit = Mock(return_value={})
    monkeypatch.setattr(rlt_bc_mc, "train_bc_monte_carlo", fit)
    if use_preset:
        runtime, flag = OFFLINE_RUNTIME, ["--runtime", "rlt-offline-actor-critic"]
        model, selection = RLT_POLICY, "pi05-rlt-actor-critic"
    else:
        runtime = tmp_path / "fit.yaml"
        runtime.write_bytes(OFFLINE_RUNTIME.read_bytes())
        flag = ["--config", str(runtime)]
        model = tmp_path / "custom-policy.yaml"
        model.write_bytes(RLT_POLICY.read_bytes())
        selection = str(model)
    assert run_cli(["--repo", str(REPO_ROOT), "train", *flag, "--model", selection,
                    "--init", "stage1", "--features", "cache", "--output", "fit", "--dry-run"]) == 0
    fit.assert_called_once_with(runtime, model_path=model, init=Path("stage1"), features=Path("cache"),
                                output_dir=Path("fit"), dry_run=True, repo=REPO_ROOT)


def test_only_canonical_offline_fit_requires_a_model(tmp_path, capsys):
    canonical = ["--runtime", "rlt-offline-actor-critic"]
    legacy_job = tmp_path / "legacy.yaml"
    legacy_job.write_text("features: cache\noutput_dir: run\n")
    for command in (
        ["train", *canonical], ["train", "prepare", *canonical, "--model", "pi05-rlt-actor-critic"],
        ["train", "--config", str(legacy_job), "--model", "pi05-rlt-actor-critic"],
    ):
        with pytest.raises(SystemExit) as invalid:
            run_cli([*command, "--dry-run"])
        assert invalid.value.code != 0 and "--model" in capsys.readouterr().err
    args = build_parser().parse_args(["train", "--config", str(legacy_job)])
    assert args.model is None and args.config == legacy_job


def test_train_overview_advertises_unified_recipe_commands(capsys):
    with pytest.raises(SystemExit) as overview:
        run_cli(["train", "--help"])
    assert overview.value.code == 0
    help_text = capsys.readouterr().out
    assert "enactive train prepare" in help_text and "enactive train --config" in help_text
    assert "--model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic" in help_text
    assert "{sft,rl" not in help_text and "train bc-mc" not in help_text and "bc_mc" not in help_text.lower()


@pytest.mark.parametrize(("recipe", "message"), [
    ({"algorithm": {"name": "ppo"}, "runtime": {"bc_mc": {}}}, "conflicting training contracts"),
    ({"algorithm": {"name": "ppo"}, "runtime": {"recipe": "offline_actor_critic"}}, "conflicting training contracts"),
    ({"runtime": {"recipe": "offline_actor_critic"}, "features": "cache", "output_dir": "run"},
     "conflicting training contracts"),
    ({"algorithm": {}}, "algorithm.name"),
    ({"unknown_recipe": {}}, "unknown_recipe"),
    ({"model": {"rlt": {}}}, "--model"),
])
def test_train_rejects_invalid_source_before_launch(tmp_path, capsys, recipe, message):
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(recipe))
    assert run_cli(["train", "--config", str(path), "--json", "--dry-run"]) != 0
    assert message in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize(("runtime", "message"), [
    ({"recipe": "unknown_fit"}, "unknown_fit"),
    ({"actor": {"objective": "behavior_cloning"}}, "put structure in --model and losses in runtime.objectives"),
    ({"recipe": "offline_actor_critic", "bc_mc": {}}, "runtime.bc_mc"),
    ({"bc_mc": {}, "device": "cpu"}, "runtime.bc_mc"),
])
def test_preflights_reject_unknown_or_mixed_runtime_selectors(tmp_path, capsys, runtime, message):
    path = tmp_path / "job.yaml"
    path.write_text(yaml.safe_dump({"runtime": runtime}))
    for command in (["train", "--dry-run"], ["train", "prepare", "--dry-run"], ["config", "validate"]):
        assert run_cli([*command, "--runtime", str(path)]) != 0
        captured = capsys.readouterr()
        assert message in captured.out + captured.err


def test_train_rejects_conflicting_source_options(capsys):
    with pytest.raises(SystemExit) as invalid:
        run_cli(["train", "--config", "job.yaml", "--runtime", "smoke-tiny", "--dry-run"])
    assert invalid.value.code != 0 and "--runtime" in capsys.readouterr().err


def test_existing_sft_explicit_runtime_takes_precedence_over_preset():
    runtime = PresetResolver(REPO_ROOT).resolve("runtime", "smoke-tiny").path
    args = build_parser().parse_args([
        "train", "--runtime", "default", "--runtime-config", str(runtime), "--init", str(TINY_INIT),
    ])
    assert args.runtime == runtime


_AUXILIARY_RUNTIME_VARIANTS = {
    "vla__navigation_current4view_mix_aux_abs.yaml",
}
_DISABLED_AUXILIARY_FLAGS = (
    "enable_relative_aux_abs_loss",
    "relative_aux_abs_loss_apply_above_t_min",
    "relative_aux_abs_loss_use_timestep_reweight",
    "relative_aux_abs_loss_use_circular_yaw",
    "loss_use_timestep_reweight",
)
_ZERO_AUXILIARY_WEIGHTS = (
    "velocity_smooth_weight",
    "relative_aux_endpoint_loss_weight",
    "relative_aux_heading_loss_weight",
    "relative_aux_yaw_range_loss_weight",
    "relative_loss_small_action_boost",
    "bridge_diversity_loss_weight",
    "bridge_branch_consistency_loss_weight",
)


def _parse_runtime_args(runtime_name: str) -> TrainingRuntimeArguments:
    argv = expand_yaml_config_args(
        [
            "--model-config-path",
            str(REPO_ROOT / "scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml"),
            "--train-runtime-config-path",
            str(REPO_ROOT / "scripts/configs/runtime" / runtime_name),
        ]
    )
    parser = HfArgumentParser(
        (
            ModelArguments,
            CoTrainDataArguments,
            TrainingRuntimeArguments,
            EnactiveTrainingArguments,
        )
    )
    _, _, runtime_args, _ = parser.parse_args_into_dataclasses(args=argv)
    return runtime_args


def test_visible_cuda_count_matches_explicit_device_list() -> None:
    assert _visible_cuda_count(None) is None
    assert _visible_cuda_count("0,1,2,3") == 4
    assert _visible_cuda_count("GPU-a,GPU-b") == 2


def test_visible_cuda_count_rejects_empty_selection() -> None:
    with pytest.raises(CliError, match="at least one"):
        _visible_cuda_count(" , ")


@pytest.mark.parametrize(("edit", "message"), [
    ("learning_raet: 0.001", "Unknown runtime configuration field training.learning_raet"),
    ("enable_relative_aux_abs_loss: true", "belongs at runtime.enable_relative_aux_abs_loss"),
    ("learning_rate: 0.001\n  learning_rate: 0.01", "duplicate key 'learning_rate'"),
    ("learning_rate: invalid", "invalid float value"),
])
def test_cli_preflights_reject_invalid_training_fields(tmp_path, capsys, edit, message):
    runtime = tmp_path / "runtime.yaml"
    path = PresetResolver(REPO_ROOT).resolve("runtime", "smoke-tiny").path
    # Keep all unrelated fields valid so the two public commands reach the parser.
    payload = yaml.safe_load(path.read_text())
    payload["training"].pop("learning_rate", None)
    runtime.write_text(yaml.safe_dump(payload, sort_keys=False).replace("training:\n", f"training:\n  {edit}\n"))
    for argv in (
        ["config", "validate", "--model", "smoke-tiny", "--data", "smoke-tiny", "--runtime", str(runtime)],
        ["--dry-run", "train", "smoke-tiny", "smoke-tiny", "--init", str(TINY_INIT), "--runtime", str(runtime), "--gpus-per-node", "1"],
    ):
        assert run_cli(["--repo", str(REPO_ROOT), *argv]) != 0
        captured = capsys.readouterr()
        assert message in captured.out + captured.err


@pytest.mark.parametrize(("overrides", "message"), [
    ({"num_machines": -1}, "must be a positive integer"),
    ({"num_processes": True}, "must be a positive integer"),
    ({"num_processes": "4"}, "must be a positive integer"),
    ({"num_processes": 3}, "must be divisible by accelerate.num_machines"),
    ({"fp16": True}, "Configure precision through runtime.compute_precision"),
    ({"fp8_config": {"fp8_backend": "TE"}}, "Runtime selects FP8 with backend defaults"),
    ({"machine_rank": 1}, "Set --node-rank or NODE_RANK"),
    ({"distributed_type": "FSDP", "fsdp_config": {"auto_wrap_policy": "NO_WRAP"}}, "FSDP wrapping is derived from the Model"),
])
def test_cli_preflights_share_source_topology_checks(tmp_path, capsys, overrides, message):
    topology = tmp_path / "topology.yaml"
    topology.write_text(yaml.safe_dump({
        "distributed_type": "MULTI_GPU", "num_machines": 2, "num_processes": 4, **overrides,
    }))
    for argv in (
        ["config", "validate", "--model", "smoke-tiny", "--data", "smoke-tiny", "--runtime", "smoke-tiny"],
        ["--dry-run", "train", "smoke-tiny", "smoke-tiny", "--init", str(TINY_INIT), "--runtime", "smoke-tiny"],
    ):
        assert run_cli(["--repo", str(REPO_ROOT), *argv, "--accelerate", str(topology)]) != 0
        captured = capsys.readouterr()
        assert (captured.out + captured.err).count(message) == 1


@pytest.mark.parametrize(("section", "key", "value"), [
    ("runtime", "gradient_accumulation_steps", 4),
    ("runtime", "per_device_train_batch_size", 8),
    ("train_runtime", "learning_rate", 0.01),
    ("data_args", "max_steps", 7),
    ("training", "prompt_path", "prompt.py"),
    ("training", "deepspeed", "other.json"),
    ("training", "fsdp_config", {}),
    ("training_args", "accelerator_config", "other.json"),
    ("runtime", "gradient_checkpointing", True),
    ("training", "use_gradient_checkpointing", True),
    ("training_args", "bf16_full_eval", True),
    ("training", "fp16_backend", "auto"),
    ("training", "output_dir", "elsewhere"),
    ("training", "local_rank", 1),
    ("training", "remove_unused_columns", False),
    ("runtime", "accelerate_config_path", "other.yaml"),
    ("training", "ignore_data_skip", False),
    ("training", "use_legacy_prediction_loop", False),
    ("runtime", "understander_memory_size", 3),
    ("data_args", "dataset_backend", "auto"),
    ("model", "disable_xformers", True),
])
def test_static_and_direct_entrypoints_reject_non_source_options(tmp_path, section, key, value):
    scope = "model" if section == "model" else "runtime"
    flag = "--model-config-path" if scope == "model" else "--train-runtime-config-path"
    path = tmp_path / f"{scope}.yaml"
    payload = {section: {key: value}}
    path.write_text(yaml.safe_dump(payload))
    for validate in (
        lambda: validate_training_yaml_configs([(scope, path, payload)]),
        lambda: expand_yaml_config_args([flag, str(path)]),
    ):
        with pytest.raises(ValueError, match=re.escape(f"{section}.{key}")):
            validate()


def test_direct_launcher_arguments_remain_available(tmp_path):
    runtime_path = tmp_path / "runtime.yaml"
    runtime_path.write_text("runtime:\n  use_gradient_checkpointing: true\ntraining:\n  tf32: false\n")
    options = parse_training_options(expand_yaml_config_args([
        "--train-runtime-config-path", str(runtime_path), "--output-dir", str(tmp_path),
        "--accelerate-config-path", "resolved.yaml", "--ignore-data-skip", "true",
        "--dataset-backend", "trajectory", "--understander-memory-size", "3",
    ]))
    assert options.use_gradient_checkpointing is True
    assert options.tf32 is False
    assert options.output_dir == str(tmp_path)
    assert options.accelerate_config_path == "resolved.yaml"
    assert options.ignore_data_skip is True
    assert options.understander_memory_size == 3
    assert options.dataset_backend == "trajectory"


def test_train_preflight_rejects_init_shape_or_missing_resume_state(tmp_path, capsys):
    argv = ["--repo", str(REPO_ROOT), "--dry-run", "train", "smoke-tiny", "smoke-tiny",
            "--runtime", "smoke-tiny", "--gpus-per-node", "1", "--output", str(tmp_path / "run")]
    for flags, detail in (
        (["--init", str(tmp_path / "missing")], "missing"),
        (["--init", str(TINY_INIT), "--set", "model.action_dim=3"], "action_dim"),
        (["--resume", str(TINY_INIT)], "checkpoint"),
    ):
        assert run_cli([*argv, *flags]) != 0
        assert detail in capsys.readouterr().err
        assert not (tmp_path / "run").exists()
    with pytest.raises(SystemExit):
        run_cli([*argv, "--init", str(TINY_INIT), "--resume", str(TINY_INIT)])


def test_config_yaml_preserves_explicit_override_in_reused_merge(tmp_path):
    config = tmp_path / "runtime.yaml"
    config.write_text(
        "defaults: &defaults {learning_rate: 0.001}\n"
        "tuned: &tuned {<<: *defaults, learning_rate: 0.002}\n"
        "training: {<<: *tuned}\n"
    )

    assert read_yaml_mapping(config)["training"] == {"learning_rate": 0.002}


def _multinode_args(**overrides):
    values = {
        "nodes": 2,
        "node_rank": 0,
        "gpus_per_node": 8,
        "main_ip": "10.119.162.77",
        "master_port": 29500,
        "output": "/data/enactive/pi05-run",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_multinode_cli_requires_explicit_per_node_contract() -> None:
    _validate_multinode_cli_contract(_multinode_args())
    _validate_multinode_cli_contract(_multinode_args(main_ip="trainer-head.cluster"))
    _validate_multinode_cli_contract(_multinode_args(main_ip="2001:db8::10"))

    with pytest.raises(CliError, match="missing --output"):
        _validate_multinode_cli_contract(_multinode_args(output=None))
    with pytest.raises(CliError, match="non-loopback hostname"):
        _validate_multinode_cli_contract(_multinode_args(main_ip="127.0.0.1"))
    with pytest.raises(CliError, match="reachable hostname"):
        _validate_multinode_cli_contract(_multinode_args(main_ip="bad_host_name"))
    with pytest.raises(CliError, match="reachable hostname"):
        _validate_multinode_cli_contract(_multinode_args(main_ip="999.999.999.999"))
    with pytest.raises(CliError, match="node-rank must be in"):
        _validate_multinode_cli_contract(_multinode_args(node_rank=2))
    with pytest.raises(CliError, match="nodes must be positive"):
        _validate_multinode_cli_contract(_multinode_args(nodes=0))


@pytest.mark.parametrize("nodes", [2, 3])
@pytest.mark.parametrize("gpu_detected", [False, True])
def test_multinode_cli_automatically_selects_registered_topology(
    tmp_path, monkeypatch, capsys, nodes, gpu_detected,
) -> None:
    detected = GpuInfo(name="test GPU", count=8, vram_gb=80.0) if gpu_detected else None
    monkeypatch.setattr(train_command, "detect_gpus", lambda: detected)

    status = run_cli([
        "--repo", str(REPO_ROOT), "--dry-run", "train", "smoke-tiny", "smoke-tiny", "--init", str(TINY_INIT),
        "--runtime", "smoke-tiny", "--set", "runtime.expected_global_batch_size=48",
        "--nodes", str(nodes), "--node-rank", str(nodes - 1), "--gpus-per-node", "8",
        "--main-ip", "192.0.2.1", "--master-port", "23456", "--output", str(tmp_path / "run"),
    ])

    captured = capsys.readouterr()
    assert status == 0, captured.err
    preset = REPO_ROOT / f"scripts/configs/runtime/accelerate/ds_zero2_g{nodes * 8}_multinode.yaml"
    assert f"ACCELERATE_CONFIG={preset.resolve()}" in captured.out
    assert f"NUM_NODES={nodes}" in captured.out
    assert f"NODE_RANK={nodes - 1}" in captured.out
    assert "NUM_GPUS_PER_NODE=8" in captured.out
    topology = yaml.safe_load(preset.read_text())
    assert (topology["num_machines"], topology["num_processes"]) == (nodes, nodes * 8)


@pytest.mark.parametrize(
    ("overrides", "preset"),
    [
        ([], "ds-zero2-g2"),
        (["--set", "runtime.parameter_ema_decay=0.99"], "fsdp-limit-all-gathers-g2"),
        (["--set", "runtime.parameter_ema_decay=0.99", "--accelerate", "ddp-g2"], "ddp-g2"),
    ],
)
def test_train_json_dry_run_selects_topology_from_effective_runtime(
    monkeypatch, capsys, overrides, preset,
) -> None:
    monkeypatch.setattr(train_command, "detect_gpus", lambda: None)

    status = run_cli([
        "--repo", str(REPO_ROOT), "--json", "--dry-run", "train", "smoke-tiny", "smoke-tiny",
        "--init", str(TINY_INIT), "--runtime", "smoke-tiny", "--gpus-per-node", "2",
        "--set", "runtime.expected_global_batch_size=2", *overrides,
    ])

    captured = capsys.readouterr()
    assert status == 0, captured.out + captured.err
    plan = json.loads(captured.out)
    expected = PresetResolver(REPO_ROOT).resolve("accelerate", preset).path
    assert plan["env"]["ACCELERATE_CONFIG"] == str(expected)


@pytest.mark.parametrize(
    ("topology_flags", "expected_error"),
    [
        (["--accelerate", "ds-zero2-g16-multinode"], "accelerate.num_machines=2"),
        (["--accelerate", "ddp-g2", "--gpus-per-node", "4"], "accelerate.num_processes=2"),
    ],
)
def test_train_dry_run_rejects_mismatched_launch_topology(
    capsys, topology_flags, expected_error,
) -> None:
    status = run_cli([
        "--repo", str(REPO_ROOT), "--json", "--dry-run", "train", "smoke-tiny", "smoke-tiny",
        "--init", str(TINY_INIT), "--runtime", "smoke-tiny",
        "--set", "runtime.expected_global_batch_size=16", *topology_flags,
    ])

    assert status != 0
    assert expected_error in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize(
    ("setting", "error"),
    [
        ("runtime.objectives={action: 0.5, action: 1.0, language: 0.0}", "duplicate key 'action'"),
        ("runtime.objectives=&cycle {action: *cycle}", "recursive YAML alias 'cycle'"),
    ],
)
def test_train_dry_run_rejects_invalid_inline_yaml_structure(monkeypatch, capsys, setting, error) -> None:
    monkeypatch.setattr(train_command, "detect_gpus", lambda: None)

    status = run_cli([
        "--repo", str(REPO_ROOT), "--json", "--dry-run", "train", "smoke-tiny", "smoke-tiny",
        "--init", str(TINY_INIT), "--runtime", "smoke-tiny", "--gpus-per-node", "1",
        "--set", setting,
    ])

    assert status != 0
    assert error in json.loads(capsys.readouterr().out)["error"]


def test_config_environment_expansion_supports_required_and_default_values(monkeypatch) -> None:
    monkeypatch.setenv("ENACTIVE_TEST_DATA", "/tmp/enactive-data")
    payload = expand_config_environment(
        {
            "required": "${ENACTIVE_TEST_DATA}/train",
            "defaulted": "${ENACTIVE_TEST_REPLAY:-datasets/dagger/replay.jsonl}",
            "missing": "${ENACTIVE_TEST_MISSING}",
        }
    )

    assert payload["required"] == "/tmp/enactive-data/train"
    assert payload["defaulted"] == "datasets/dagger/replay.jsonl"
    assert payload["missing"] == "${ENACTIVE_TEST_MISSING}"


@pytest.mark.parametrize(
    ("global_batch", "world_size", "per_device"),
    ((48, 2, 24), (48, 3, 16), (48, 4, 12), (48, 8, 6), (128, 8, 16)),
)
def test_auto_batch_preserves_joint_position_global_batch(
    global_batch: int,
    world_size: int,
    per_device: int,
) -> None:
    runtime = {
        "runtime": {"expected_global_batch_size": global_batch},
        "training": {
            "per_device_train_batch_size": "auto",
            "gradient_accumulation_steps": 1,
        },
    }

    resolved = _materialize_auto_batch(runtime, world_size=world_size)

    assert resolved["training"]["per_device_train_batch_size"] == per_device
    assert per_device * world_size == global_batch
    assert runtime["training"]["per_device_train_batch_size"] == "auto"


def test_auto_batch_rejects_non_divisible_layout() -> None:
    runtime = {
        "runtime": {"expected_global_batch_size": 48},
        "training": {
            "per_device_train_batch_size": "auto",
            "gradient_accumulation_steps": 1,
        },
    }

    with pytest.raises(CliError, match="must be divisible"):
        _materialize_auto_batch(runtime, world_size=5)


def test_sft_auto_batch_and_trainer_share_section_ownership(tmp_path):
    from enactive.training.sft.batch_contract import resolve_training_batch_size

    payload = {"runtime": {"expected_global_batch_size": 8, "gradient_accumulation_steps": 4},
               "training": {"per_device_train_batch_size": "auto"}}
    with pytest.raises(CliError, match=r"runtime\.gradient_accumulation_steps belongs at training\."):
        _materialize_auto_batch(payload, world_size=2)

    payload["training"]["gradient_accumulation_steps"] = payload["runtime"].pop("gradient_accumulation_steps")
    for source in (payload, {"train_runtime": payload["runtime"], "training_args": payload["training"]},
                   {**payload["runtime"], **payload["training"]}):
        resolved = _materialize_auto_batch(source, world_size=2)
        path = tmp_path / "runtime.yaml"
        path.write_text(yaml.safe_dump(resolved))
        args = parse_training_options(expand_yaml_config_args(["--train-runtime-config-path", str(path)]))
        assert args.gradient_accumulation_steps == 4
        batch = resolve_training_batch_size(args, expected_global_batch_size=args.expected_global_batch_size, world_size=2)
        assert batch * args.gradient_accumulation_steps * 2 == args.expected_global_batch_size == 8


def test_all_runtime_configs_are_topology_neutral() -> None:
    runtime_name = re.compile(
        r"^[a-z0-9]+(?:_[a-z0-9]+)*__[a-z0-9]+(?:_[a-z0-9]+)*$"
    )
    forbidden_name = re.compile(
        r"(?:_b\d+|_ga\d+|_h\d+|_g(?:[2-9]|[1-9]\d+)(?:_|$)|\d+epochs?|run\d+|multinode)"
    )
    for path in sorted((REPO_ROOT / "scripts/configs/runtime").glob("*.yaml")):
        payload = yaml.safe_load(path.read_text()) or {}
        runtime = payload.get("runtime") or {}
        training = payload.get("training") or {}
        assert runtime_name.fullmatch(path.stem), path.name
        assert not forbidden_name.search(path.stem), path.name
        if runtime_recipe(payload) is None:
            assert isinstance(runtime.get("expected_global_batch_size"), int), path.name
            assert training.get("per_device_train_batch_size") == "auto", path.name
        report = validate_config_bundle(runtime_config=payload, repo=REPO_ROOT)
        assert not report.errors, (path.name, report.errors)


def test_standard_runtime_configs_disable_auxiliary_losses() -> None:
    defaults = TrainingRuntimeArguments()
    for key in _DISABLED_AUXILIARY_FLAGS:
        assert getattr(defaults, key) is False, ("TrainingRuntimeArguments", key)
    for key in _ZERO_AUXILIARY_WEIGHTS:
        assert float(getattr(defaults, key)) == 0.0, ("TrainingRuntimeArguments", key)

    for path in sorted((REPO_ROOT / "scripts/configs/runtime").glob("*.yaml")):
        if path.name in _AUXILIARY_RUNTIME_VARIANTS:
            continue
        payload = yaml.safe_load(path.read_text()) or {}
        runtime = payload.get("runtime") or {}
        for key in _DISABLED_AUXILIARY_FLAGS:
            assert runtime.get(key, False) is False, (path.name, key)
        for key in _ZERO_AUXILIARY_WEIGHTS:
            assert float(runtime.get(key, 0.0)) == 0.0, (path.name, key)


def test_aux_abs_runtime_is_an_explicit_single_purpose_variant() -> None:
    base_path = REPO_ROOT / "scripts/configs/runtime/vla__navigation_current4view_mix.yaml"
    aux_path = REPO_ROOT / "scripts/configs/runtime/vla__navigation_current4view_mix_aux_abs.yaml"
    base = yaml.safe_load(base_path.read_text()) or {}
    aux = yaml.safe_load(aux_path.read_text()) or {}

    allowed_differences = {
        "enable_relative_aux_abs_loss",
        "relative_aux_abs_loss_apply_above_t_min",
        "relative_aux_abs_loss_use_timestep_reweight",
        "relative_aux_abs_loss_use_circular_yaw",
    }
    base_runtime = base["runtime"]
    aux_runtime = aux["runtime"]
    assert base["training"] == aux["training"]
    assert {
        key
        for key in base_runtime.keys() | aux_runtime.keys()
        if base_runtime.get(key) != aux_runtime.get(key)
    } == allowed_differences
    for key in allowed_differences:
        assert base_runtime[key] is False
        assert aux_runtime[key] is True
    assert aux_runtime["relative_aux_abs_loss_t_min"] == 0.4
    assert aux_runtime["loss_use_timestep_reweight"] is False
    assert aux_runtime["velocity_smooth_weight"] == 0.0


def test_navigation_runtime_parses_auxiliary_losses_as_disabled() -> None:
    runtime_args = _parse_runtime_args("vla__navigation_current4view_mix.yaml")

    for key in _DISABLED_AUXILIARY_FLAGS:
        assert getattr(runtime_args, key) is False, key
    for key in _ZERO_AUXILIARY_WEIGHTS:
        assert float(getattr(runtime_args, key)) == 0.0, key


def test_aux_abs_runtime_parses_only_selected_auxiliary_loss_as_enabled() -> None:
    runtime_args = _parse_runtime_args(
        "vla__navigation_current4view_mix_aux_abs.yaml"
    )

    assert runtime_args.enable_relative_aux_abs_loss is True
    assert runtime_args.relative_aux_abs_loss_apply_above_t_min is True
    assert runtime_args.relative_aux_abs_loss_t_min == 0.4
    assert runtime_args.relative_aux_abs_loss_use_timestep_reweight is True
    assert runtime_args.relative_aux_abs_loss_use_circular_yaw is True
    assert runtime_args.loss_use_timestep_reweight is False
    for key in _ZERO_AUXILIARY_WEIGHTS:
        assert float(getattr(runtime_args, key)) == 0.0, key


def test_accelerate_configs_do_not_own_training_values() -> None:
    from accelerate.commands.config.config_args import ClusterConfig

    accelerate_name = re.compile(
        r"^(?:ddp|ds_zero\d+(?:_offload)?|fsdp_[a-z0-9]+(?:_[a-z0-9]+)*)"
        r"_g[1-9]\d*(?:_[a-z0-9]+)*$"
    )
    forbidden_name = re.compile(r"(?:_b\d+|_ga\d+|_h\d+|\d+epochs?|run\d+)")
    for path in sorted((REPO_ROOT / "scripts/configs/runtime/accelerate").glob("*.yaml")):
        payload = yaml.safe_load(path.read_text()) or {}
        validate_source_accelerate_config(payload)
        assert "mixed_precision" not in payload, path.name
        assert "machine_rank" not in payload, path.name
        projected = materialize_accelerate_config_for_model(payload, None)
        launch_config = ClusterConfig(**ClusterConfig.process_config(projected))
        assert launch_config.mixed_precision == "no", path.name
        assert accelerate_name.fullmatch(path.stem), path.name
        assert not forbidden_name.search(path.stem), path.name
        deepspeed = payload.get("deepspeed_config")
        if isinstance(deepspeed, dict):
            assert set(RUNTIME_FIELDS).isdisjoint(deepspeed), path.name
            assert {key: launch_config.deepspeed_config[key] for key in RUNTIME_FIELDS} == dict.fromkeys(RUNTIME_FIELDS, "auto")
        report = validate_config_bundle(accelerate_config=payload, repo=REPO_ROOT)
        assert not report.errors, (path.name, report.errors)


def test_fsdp_projection_sets_model_wrap_and_uses_native_limit_default(tmp_path, monkeypatch):
    from accelerate.commands import launch
    from accelerate.utils import launch as launch_utils
    from accelerate.utils import FullyShardedDataParallelPlugin

    ref = PresetResolver(REPO_ROOT).resolve("accelerate", "fsdp-limit-all-gathers-g2")
    source = read_yaml_mapping(ref.path)
    model = {"model": {"understander_backend": "qwen3_vl"}}
    resolved = materialize_accelerate_config_for_model(source, model)
    assert "fsdp_transformer_layer_cls_to_wrap" not in source["fsdp_config"]
    assert "fsdp_limit_all_gathers" not in resolved["fsdp_config"]
    path = tmp_path / "accelerate.yaml"
    path.write_text(yaml.safe_dump(resolved))
    child_env = {}

    def capture(args):
        child_env.update(launch_utils.prepare_multi_gpu_env(args))

    monkeypatch.setattr(launch, "multi_gpu_launcher", capture)
    monkeypatch.setattr(launch_utils, "is_port_in_use", lambda port: False)
    parser = launch.launch_command_parser()
    launch.launch_command(parser.parse_args(["--config_file", str(path), "train_enactive.py"]))
    assert child_env["FSDP_AUTO_WRAP_POLICY"] == "TRANSFORMER_BASED_WRAP"
    assert child_env["FSDP_TRANSFORMER_CLS_TO_WRAP"] == "Qwen3VLTextDecoderLayer"
    assert child_env["FSDP_USE_ORIG_PARAMS"] == "true"
    assert child_env["FSDP_ACTIVATION_CHECKPOINTING"] == "false"
    assert FullyShardedDataParallelPlugin.__dataclass_fields__["limit_all_gathers"].default is True


def test_existing_fsdp_snapshots_ignore_only_legacy_boilerplate():
    ref = PresetResolver(REPO_ROOT).resolve("accelerate", "fsdp-limit-all-gathers-g2")
    requested = materialize_accelerate_config_for_model(read_yaml_mapping(ref.path), None)
    fsdp = requested["fsdp_config"]
    existing = {
        **requested, "machine_rank": 0, "downcast_bf16": "no", "main_training_function": "main",
        "tpu_env": [], "tpu_use_cluster": False, "tpu_use_sudo": False, "use_cpu": False,
        "fsdp_config": {**fsdp, "fsdp_limit_all_gathers": True, "fsdp_activation_checkpointing": False},
    }
    assert resolved_accelerate_configs_match(existing, requested)
    existing["fsdp_config"]["fsdp_use_orig_params"] = False
    assert not resolved_accelerate_configs_match(existing, requested)


def test_training_launch_selection_does_not_branch_on_model_file_names() -> None:
    for relative in (
        "cli/commands/train.py",
        "cli/commands/gpu.py",
        "cli/commands/distributed.py",
        "scripts/entrypoints/train/train_enactive.sh",
    ):
        source = (REPO_ROOT / relative).read_text(encoding="utf-8")
        assert "paligemma_action_" not in source, relative
        assert "layerwise-paligemma-action-" not in source, relative


def test_core_configs_do_not_embed_machine_or_legacy_brand_paths() -> None:
    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)

    paths = [
        *(REPO_ROOT / "scripts/configs/models").glob("*.yaml"),
        *(REPO_ROOT / "scripts/configs/data").glob("*.yaml"),
        *(REPO_ROOT / "scripts/configs/runtime").glob("*.yaml"),
    ]
    for path in sorted(paths):
        payload = yaml.safe_load(path.read_text()) or {}
        for value in strings(payload):
            assert not value.startswith("/"), (path.name, value)
            assert "xnav" not in value.lower(), (path.name, value)


def test_resolved_training_configs_are_immutable(tmp_path) -> None:
    configs = {
        "model": {"model": {"model_type": "layerwise", "generator_core": "action_flow"}},
        "data": {"datasets": []},
        "runtime": {"training": {"per_device_train_batch_size": 12}},
        "accelerate": {"num_processes": 4},
    }
    sources = {key: tmp_path / f"source-{key}.yaml" for key in configs}

    paths, accelerate = _persist_resolved_configs(
        repo=tmp_path,
        output_dir=tmp_path / "run",
        configs=configs,
        sources=sources,
        overrides=["training.num_train_epochs=4"],
        world_size=4,
    )

    assert yaml.safe_load(paths["runtime"].read_text())["training"]["per_device_train_batch_size"] == 12
    assert accelerate is not None
    assert yaml.safe_load(accelerate.read_text())["num_processes"] == 4
    sources_payload = yaml.safe_load((tmp_path / "run/resolved_configs/sources.yaml").read_text())
    assert sources_payload["overrides"] == ["training.num_train_epochs=4"]
    assert sources_payload["world_size"] == 4
    assert sources_payload["sources"]["model"] == "source-model.yaml"

    changed = {**configs, "runtime": {"training": {"per_device_train_batch_size": 6}}}
    with pytest.raises(CliError, match="differs from the existing run contract"):
        _persist_resolved_configs(
            repo=tmp_path,
            output_dir=tmp_path / "run",
            configs=changed,
            sources=sources,
            overrides=["training.num_train_epochs=4"],
            world_size=4,
        )
