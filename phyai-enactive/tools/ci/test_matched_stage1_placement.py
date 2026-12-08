"""Deployment overrides retain the reviewed initialization config binding."""

from argparse import Namespace
import json
from pathlib import Path
import sys

import pytest
from omegaconf import OmegaConf

pytest.importorskip("rlinf")
pytest.importorskip("ray")


@pytest.mark.parametrize("execution,expected", [("split", "split"), ("joint", "joint"), ("joint_rotary", "joint")])
def test_public_attention_argument_normalizes_legacy_alias(monkeypatch, tmp_path, execution, expected):
    from tools.ci import pi05_maniskill_stage1 as stage1

    seen = []
    monkeypatch.setattr(stage1, "prepare", lambda args: (seen.append(args), {"dry_run": True}))
    argv = [
        "pi05_maniskill_stage1",
        "--dry-run",
        "--provenance-sha256",
        "fixture",
        "--training-attention-execution",
        execution,
    ]
    for name in ("upstream-root", "config", "checkpoint", "reference-dir", "provenance", "output"):
        argv.extend(("--" + name, str(tmp_path / name)))
    monkeypatch.setattr(sys, "argv", argv)
    stage1.main()
    assert seen[0].training_attention_execution == expected


@pytest.mark.parametrize("placement", [None, "1-2"])
def test_prepare_keeps_original_config_and_selects_explicit_placement(tmp_path, monkeypatch, placement):
    import rlinf
    import rlinf.config
    from tools.ci import pi05_e2e, pi05_maniskill_stage1 as stage1

    config = tmp_path / "original.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "cluster": {"num_nodes": 1, "component_placement": {"actor,env,rollout": "all"}},
                "actor": {
                    "model": {
                        "model_type": "openpi_rlinf",
                        "precision": None,
                        "openpi": {
                            "config_name": "pi05_rlt_maniskill_joint",
                            "rlt_alpha": 1.0,
                            "rlt_image_only": False,
                            "rlt_use_mask": True,
                        },
                    },
                    "fsdp_config": {"amp_autocast": {"enabled": False}},
                    "micro_batch_size": 8,
                    "global_batch_size": 256,
                },
                "runner": {"max_steps": 2000, "save_interval": 1000, "logger": {}},
            }
        ),
        config,
    )
    original = config.read_bytes()
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "native-initial.json").write_text(
        json.dumps({"passed": True, "config_sha256": stage1.file_sha256(config)})
    )
    monkeypatch.setattr(stage1.subprocess, "check_output", lambda cmd, **_: stage1.PIN if "rev-parse" in cmd else "")
    monkeypatch.setattr(stage1, "verify_pretrained_provenance", lambda *_: {"verified": True})
    monkeypatch.setattr(pi05_e2e, "checkpoint_digest", lambda *_: "fixture")
    seen = []
    monkeypatch.setattr(rlinf.config, "validate_cfg", lambda cfg: seen.append(cfg) or cfg)
    args = Namespace(
        upstream_root=Path(rlinf.__file__).resolve().parents[1],
        config=config,
        checkpoint=tmp_path,
        reference_dir=reference,
        provenance=tmp_path / "provenance.json",
        provenance_sha256="fixture",
        output=tmp_path / "result",
        float32_matmul_precision="high",
        actor_placement=placement,
        max_steps=2000,
        micro_batch_size=1,
        global_batch_size=None,
        actor_seed=None,
        trace_path=None,
        fp32_patch_path=None,
        operators=None,
        no_save=False,
        dry_run=True,
    )
    cfg, receipt = stage1.prepare(args)
    assert cfg.actor.global_batch_size == 256 and cfg.actor.micro_batch_size == 1
    assert cfg.cluster.component_placement == {"actor,env,rollout": placement or "all"}
    assert seen[0] is cfg  # The real runtime validator receives this placement before launching.
    assert receipt["actor_placement_override"] == placement
    assert receipt["original_config_sha256"] == stage1.file_sha256(config)
    assert config.read_bytes() == original
