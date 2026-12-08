from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cli import app
from cli.commands import tool
from cli.core.config import write_yaml


@pytest.mark.parametrize("outer_flags", [[], ["--dry-run", "--json", "--env", "OUTER=yes"]])
def test_tool_remainder_preserves_global_option_names(monkeypatch, outer_flags) -> None:
    forwarded = ["--env", "INNER=yes", "--dry-run", "--json", "--repo", "/inner", "--quiet"]
    calls = []

    def capture(args, command, *, cwd):
        calls.append((args, command, cwd))
        return 0

    monkeypatch.setattr(tool, "run_process", capture)
    result = app.run([
        "tool", "run", "rl/inspect_ue_run.py", *outer_flags, "--", *forwarded,
    ])

    assert result == 0
    assert len(calls) == 1
    args, command, cwd = calls[0]
    assert command[2:] == forwarded
    assert args.tool_args == forwarded
    assert args.dry_run is bool(outer_flags)
    assert args.json is bool(outer_flags)
    assert args.quiet is False
    assert args.env == (["OUTER=yes"] if outer_flags else [])
    assert args.repo == cwd


@pytest.mark.parametrize("flags", [["--json", "--dry-run"], ["--dry-run"], ["--print-cmd"]])
def test_cli_preview_masks_credentials_passed_to_child(tmp_path, capsys, flags) -> None:
    (tmp_path / "enactive").mkdir()
    (tmp_path / "pyproject.toml").touch()
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "probe.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "assert os.environ['OPENAI_API_KEY'] == 'fixture-cli-secret'\n"
        "assert os.environ['WANDB_MODE'] == 'offline'\n"
        "Path('child-ran').touch()\n",
        encoding="utf-8",
    )
    env_file = tmp_path / "probe.env"
    env_file.write_text("OPENAI_API_KEY=fixture-env-file-secret\nWANDB_MODE=offline\n", encoding="utf-8")

    status = app.run([
        "--repo", str(tmp_path), *flags, "--env-file", str(env_file),
        "--env", "OPENAI_API_KEY=fixture-cli-secret", "tool", "run", "probe.py",
    ])

    assert status == 0
    rendered = capsys.readouterr().out
    assert "fixture-cli-secret" not in rendered
    assert "fixture-env-file-secret" not in rendered
    if "--json" in flags:
        assert json.loads(rendered)["env"] == {"OPENAI_API_KEY": "<redacted>", "WANDB_MODE": "offline"}
    else:
        assert "OPENAI_API_KEY=<redacted>" in rendered and "WANDB_MODE=offline" in rendered
    assert (tmp_path / "child-ran").is_file() == ("--print-cmd" in flags)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--help"], "usage: enactive "),
        (["tokenizer", "--help"], "usage: enactive tokenizer "),
        (["benchmark", "--help"], "usage: enactive benchmark "),
        (["online", "--help"], "usage: enactive online "),
        (["online", "server", "--help"], "usage: enactive online server "),
        (["online", "habitat", "--help"], "usage: enactive online habitat "),
        (["--repo", "online", "online", "client", "--help"], "usage: enactive online client "),
        (["online", "client", "--backend", "ue", "--dry-run", "--print-cmd"], "deploy_client.py --backend ue"),
        (["eval", "data", "--help"], "usage: enactive eval data "),
    ],
)
def test_cli_starts_without_optional_runtime_dependencies(argv, expected) -> None:
    result = subprocess.run(
        [
            sys.executable, "-c",
            "import sys\n"
            "sys.modules.update(dict.fromkeys(('torch', 'transformers', 'tensorflow', 'diffusers', 'PIL', 'tomli')))\n"
            "from cli.app import run\n"
            "raise SystemExit(run(sys.argv[1:]))",
            *argv,
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert expected in result.stdout


def test_config_list_rejects_duplicate_preset_aliases(tmp_path, capsys) -> None:
    (tmp_path / "enactive").mkdir()
    (tmp_path / "pyproject.toml").touch()
    presets = tmp_path / "cli" / "presets"
    presets.mkdir(parents=True)
    (presets / "models.yaml").write_text("aliases:\n  default: first\n  default: second\n")

    assert app.run(["--repo", str(tmp_path), "config", "list", "models"]) != 0
    assert "duplicate key 'default'" in capsys.readouterr().err


@pytest.mark.parametrize("bad_config", [None, "[]"])
def test_online_server_reports_invalid_checkpoint_as_json(tmp_path, capsys, bad_config) -> None:
    if bad_config is not None:
        (tmp_path / "config.json").write_text(bad_config, encoding="utf-8")

    status = app.run(["--json", "online", "server", str(tmp_path), "--high-policy", "off", "--dry-run"])

    assert status != 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert str(tmp_path / "config.json") in payload["error"]


def test_distributed_plan_reports_invalid_auto_batch_as_json(capsys) -> None:
    status = app.run([
        "--json", "distributed", "plan", "--runtime", "pi05-joint-bf16-diagnostics",
        "--nodes", "1", "--gpus-per-node", "3",
    ])

    assert status != 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "must be divisible" in payload["error"]


def test_distributed_plan_enforces_gradient_accumulation_section(tmp_path, capsys) -> None:
    path = tmp_path / "runtime.yaml"
    config = {
        "training": {"per_device_train_batch_size": "auto"},
        "runtime": {"expected_global_batch_size": 8, "gradient_accumulation_steps": 4},
    }
    argv = ["--json", "distributed", "plan", "--runtime", str(path), "--gpus-per-node", "2", "--allow-missing"]
    write_yaml(path, config)
    assert app.run(argv) != 0
    error = json.loads(capsys.readouterr().out)["error"]
    assert str(path) in error
    assert "runtime.gradient_accumulation_steps belongs at training.gradient_accumulation_steps" in error

    config["training"]["gradient_accumulation_steps"] = config["runtime"].pop("gradient_accumulation_steps")
    write_yaml(path, config)
    assert app.run(argv) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["per_device_train_batch_size"] == 1
    assert plan["gradient_accumulation_steps"] == 4
    assert plan["global_batch_size"] == 8


def test_distributed_plan_checks_topology_node_count(capsys) -> None:
    status = app.run([
        "--json", "distributed", "plan", "--runtime", "pi05-joint-bf16-diagnostics",
        "--nodes", "2", "--gpus-per-node", "4", "--allow-missing",
    ])

    assert status != 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "accelerate.num_machines=1, expected 2" in payload["error"]


@pytest.mark.parametrize("argv", [
    ["tools", "list"], ["checkpoint", "validate", "policy"], ["dist", "--help"],
    ["tok", "--help"], ["dagger", "visualize"],
    ["data", "window16-dist", "default"], ["data", "traj-window-dist", "default"],
    ["train", "--auto"],
])
def test_retired_command_names_are_not_aliases(argv) -> None:
    with pytest.raises(SystemExit) as exc:
        app.run(argv)
    assert exc.value.code == 2
