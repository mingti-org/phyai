from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from cli.app import build_parser
from cli.core.golden_path import (
    _layout,
    _run_command,
    _setup_plan,
)
from cli.commands import openpi
from cli.core import golden_path
from cli.core.errors import CliError
from enactive.modeling.ops.attention_spec import ATTENTION_SCALED_DOT_PRODUCT_SDPA


def _args() -> SimpleNamespace:
    return SimpleNamespace(
        repo=Path(__file__).resolve().parents[2],
        max_shard_size="5GB",
        device="cuda",
        offload_model_before_vae=False,
    )


def test_golden_path_commands_use_packaged_modules(tmp_path: Path) -> None:
    args = _args()
    layout = _layout(str(tmp_path / "enactive-golden-contract"))

    setup = [str(part) for part in _setup_plan(args, layout)[0]]
    run = [str(part) for part in _run_command(args, layout)]

    assert setup[1:4] == ["-m", "enactive.modeling.models.layerwise.video_action_flow.init_export", "--reference-path"]
    assert run[1:3] == ["-m", "enactive.modeling.models.layerwise.video_action_flow.video_generation"]
    assert not any("tools/cosmos3" in part for part in setup + run)


@pytest.fixture
def golden_workspace(tmp_path, monkeypatch):
    args = _args()
    args.workspace = tmp_path
    args.profile = golden_path.COSMOS3_PROFILE
    args.dry_run = False
    args.force = False
    layout = _layout(tmp_path)
    layout.checkpoint.mkdir()
    layout.results.mkdir()
    task = {
        name: getattr(golden_path, "COSMOS3_" + name.upper())
        for name in ("num_frames", "height", "width", "fps", "steps", "guidance_scale", "decoded_frames_sha256")
    }
    (layout.checkpoint / "config.json").write_text(json.dumps({
        "model_type": "layerwise", "generator_core": "video_action_flow",
        "operators": {"mot_attention": {"numerics": "scaled_dot_product", "backend": "torch_sdpa"}},
        "vae_config": {"latent_channels": 16},
    }))
    (layout.checkpoint / "model.safetensors").touch()
    layout.manifest.write_text(json.dumps({
        "profile": args.profile, "source": {"revision": golden_path.COSMOS3_REVISION}, "task": task,
    }))
    layout.run_manifest.write_text(json.dumps({
        "status": "complete",
        "model_contract": {
            "operators": {
                "mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA.to_dict(),
            }
        },
        "prompt_path": golden_path.COSMOS3_PROMPT_PATH, "prompt": golden_path.COSMOS3_PROMPT,
        "dtype": golden_path.COSMOS3_DTYPE, "seed": golden_path.COSMOS3_SEED, "video": task,
    }))
    monkeypatch.setattr(golden_path, "_video_check", lambda _: (True, "video decode outside metadata test scope"))
    return args, layout


@pytest.mark.parametrize("damage", [None, "checkpoint_missing", "checkpoint_old_name", "run_missing", "run_old_name"])
def test_golden_verify_requires_independently_recorded_attention(golden_workspace, damage):
    args, layout = golden_workspace
    if damage:
        checkpoint = damage.startswith("checkpoint")
        path = layout.checkpoint / "config.json" if checkpoint else layout.run_manifest
        payload = json.loads(path.read_text())
        contract = payload if checkpoint else payload["model_contract"]
        del contract["operators"]
        if damage.endswith("old_name"):
            contract["mot_attn_implementation"] = "sdpa"
        path.write_text(json.dumps(payload))
    assert golden_path.verify_golden_path(args, emit_result=False) == (1 if damage else 0)


@pytest.mark.parametrize("config", [{}, {"mot_attn_implementation": "sdpa"}, {"operators": {"mot_attention": {"numerics": "qk_softmax_fp32", "backend": "torch_eager"}}}])
def test_golden_run_rejects_missing_or_noncanonical_attention_before_launch(golden_workspace, config, monkeypatch):
    args, layout = golden_workspace
    (layout.checkpoint / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(golden_path, "run_process", lambda *args, **kwargs: pytest.fail("invalid checkpoint launched"))
    with pytest.raises(CliError, match="requires operators.mot_attention"):
        golden_path.run_golden_path(args)


def test_replaced_cosmos3_converters_are_removed() -> None:
    root = Path(__file__).resolve().parents[2]
    assert not (root / "tools/cosmos3/convert_reference_ckpt.py").exists()
    assert not (root / "tools/cosmos3/build_omni_init_checkpoint.py").exists()


def test_openpi_converter_runs_as_repo_module(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def _capture(_args, command, *, cwd, env):
        captured["command"] = [str(part) for part in command]
        captured["cwd"] = cwd
        captured["env"] = env
        return 0

    monkeypatch.setattr(openpi, "run_process", _capture)
    args = SimpleNamespace(
        repo=Path(__file__).resolve().parents[2],
        openpi_checkpoint=tmp_path / "source",
        output_dir=tmp_path / "policy",
        dtype="float32",
        max_shard_size="5GB",
        action_horizon=None,
        discrete_state_input=None,
        normalization_json=tmp_path / "normalization.json",
        policy_tokenizer=tmp_path / "policy_tokenizer.model",
        skip_save=False,
    )
    assert openpi.convert(args) == 0
    assert captured["command"][1:3] == ["-m", "tools.openpi.convert_openpi_pi05_to_policy"]
    assert captured["command"][captured["command"].index("--normalization-json") + 1] == str(
        args.normalization_json
    )
    assert captured["command"][captured["command"].index("--policy-tokenizer") + 1] == str(
        args.policy_tokenizer
    )
    assert captured["cwd"] == args.repo
    assert captured["env"] == {"CUDA_VISIBLE_DEVICES": ""}


def _fast_args(*extra: str):
    parser = build_parser()
    return parser.parse_args([
        "openpi", "convert-fast", "--openpi-checkpoint", "/source/params",
        "--output-dir", "/output/policy", "--policy-tokenizer", "/assets/tokenizer.model",
        "--action-dim", "8", "--action-horizon", "10", *extra,
    ])


@pytest.mark.parametrize("statistics", [("--normalization-json", "/source/norm_stats.json"), ("--asset-id", "droid")])
def test_fast_converter_forwards_explicit_contract_on_cpu(monkeypatch, statistics) -> None:
    captured = {}

    def capture(_args, command, *, cwd, env):
        captured.update(command=[str(value) for value in command], cwd=cwd, env=env)
        return 0

    monkeypatch.setattr(openpi, "run_process", capture)
    args = _fast_args(
        *statistics, "--policy-input-json", "/assets/policy_input.json",
        "--processor-path", "/assets/processor", "--max-token-len", "250",
        "--action-token-max-length", "320", "--dtype", "bfloat16",
    )
    args.repo = Path(__file__).resolve().parents[2]
    assert args.func(args) == 0
    command = captured["command"]
    assert command[1:3] == ["-m", "tools.openpi.convert_openpi_fast_to_policy"]
    forwarded = dict(zip(command[3::2], command[4::2], strict=True))
    assert forwarded["--action-dim"] == "8"
    assert forwarded["--action-horizon"] == "10"
    assert forwarded["--action-token-max-length"] == "320"
    assert forwarded["--max-token-len"] == "250"
    assert forwarded["--processor-path"] == "/assets/processor"
    assert forwarded["--policy-input-json"] == "/assets/policy_input.json"
    assert forwarded[statistics[0]] == statistics[1]
    assert forwarded["--policy-tokenizer"] == "/assets/tokenizer.model"
    assert forwarded["--dtype"] == "bfloat16"
    assert captured["env"] == {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"}
    assert captured["cwd"] == args.repo


def test_fast_converter_preserves_initialization_defaults_and_rejects_ambiguous_stats() -> None:
    args = _fast_args()
    assert args.processor_path is None
    assert args.normalization_json is None and args.asset_id is None
    assert args.policy_input_json is None and args.max_token_len == 250
    assert args.action_token_max_length == 256 and args.dtype == "float32"
    with pytest.raises(SystemExit):
        _fast_args("--normalization-json", "stats.json", "--asset-id", "droid")
    assert openpi.OPENPI_OBJECT_ROOTS["pi0-fast-base"] == "checkpoints/pi0_fast_base/"
    assert openpi.OPENPI_OBJECT_ROOTS["pi0-fast-droid"] == "checkpoints/pi0_fast_droid/"
