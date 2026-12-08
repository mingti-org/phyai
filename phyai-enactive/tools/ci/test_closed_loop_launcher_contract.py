from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from cli.app import build_parser


MODULE_PATH = Path(__file__).resolve().parents[1] / "eval" / "launch_closed_loop_val_unseen_8shard.py"
SPEC = importlib.util.spec_from_file_location("closed_loop_launcher", MODULE_PATH)
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


def _write_empty_safetensors(path: Path) -> None:
    header = json.dumps(
        {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        separators=(",", ":"),
    ).encode("utf-8")
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 4)


def test_full_habitat_launcher_pins_historical_eval_contract():
    env = launcher.HISTORICAL_HABITAT_EVAL_ENV

    assert json.loads(env["ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE"]) == {
        "sampling": {"mode": "arc_eqfar", "k": 2.5, "recent_m": 3.0,
                     "include_start": True, "include_current": True},
    }
    assert not any(key.startswith("ENACTIVE_SIM_HISTORY_SCHEDULER") for key in env)
    assert "ENACTIVE_SIM_ACTION_EXECUTE_HORIZON" not in env
    assert "ENACTIVE_SIM_MAX_ACTIONS_PER_RESPONSE" not in env
    assert env["ENACTIVE_SIM_STOP_MODE"] == "raw"
    assert env["ENACTIVE_SIM_HIGH_POLICY"] == "off"
    assert env["ENACTIVE_SIM_LOW_POLICY_MODE"] == "model"
    assert env["ENACTIVE_DAGGER_COLLECT"] == "0"
    assert env["ENACTIVE_REDUCE_ACTION_HORIZON_STATS"] == "1"


@pytest.mark.parametrize("override", [None, '{"sampling":{"mode":"latest","include_start":false}}'])
def test_online_server_defaults_to_checkpoint_history_contract(tmp_path, override) -> None:
    repo = Path(__file__).resolve().parents[2]
    wrapper = tmp_path / "scripts/entrypoints/realworld/run_server.sh"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text(
        (repo / "scripts/entrypoints/realworld/run_server.sh").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(
        f"#!{sys.executable}\nimport json, os\n"
        "print(json.dumps({k: v for k, v in os.environ.items() "
        "if k.startswith(('ENACTIVE_SIM_HISTORY_', 'ENACTIVE_SIM_UNDERSTANDER_SAMPLING_', "
        "'ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_'))}))\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("ENACTIVE_SIM_HISTORY_", "ENACTIVE_SIM_UNDERSTANDER_SAMPLING_",
                                  "ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_"))}
    env["MODEL"] = "checkpoint"
    if override is not None:
        env["ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE"] = override
    result = subprocess.run(["bash", str(wrapper)], env=env, capture_output=True, text=True, check=True)

    expected = {} if override is None else {"ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE": override}
    assert json.loads(result.stdout.splitlines()[-1]) == expected


def test_local_closed_loop_launcher_has_a_finite_retry_budget() -> None:
    repo = Path(__file__).resolve().parents[2]
    launcher_source = (
        repo / "scripts/entrypoints/eval/policy_server_eval.sh"
    ).read_text(encoding="utf-8")

    assert 'MAX_ATTEMPTS="${ENACTIVE_EVAL_MAX_ATTEMPTS:-3}"' in launcher_source
    assert '[[ "$attempt" -ge "$MAX_ATTEMPTS" ]]' in launcher_source
    assert "failed attempts=$attempt" in launcher_source

    args = build_parser().parse_args(
        [
            "online",
            "closed-loop",
            "checkpoint",
            "--prompt",
            "prompt.py",
            "--port",
            "9998",
            "--gpu",
            "0",
            "--max-attempts",
            "5",
        ]
    )
    assert args.max_attempts == 5


def test_launcher_resolves_prompt_from_checkpoint(tmp_path):
    repo = tmp_path / "repo"
    checkpoint = repo / "output" / "run" / "checkpoint-1"
    prompt = repo / "scripts" / "configs" / "prompts" / "current4view.py"
    checkpoint.mkdir(parents=True)
    prompt.parent.mkdir(parents=True)
    prompt.write_text("NUM_UNDERSTANDER_IMAGES = 10\n", encoding="utf-8")
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig

    ActionFlowConfig(prompt_path="scripts/configs/prompts/current4view.py").to_json_file(
        checkpoint / "config.json", use_diff=False,
    )
    (checkpoint / "vla_metadata.json").write_text("{}\n", encoding="utf-8")
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"global_step": 1}) + "\n",
        encoding="utf-8",
    )
    _write_empty_safetensors(checkpoint / "model.safetensors")
    resolved, source = launcher._resolve_prompt(checkpoint, repo, None)

    assert Path(resolved) == Path("scripts/configs/prompts/current4view.py")
    assert source == "model.config.prompt_path"
