"""Compiler contracts enter before construction and guard native exact resume."""

from argparse import Namespace
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

pytest.importorskip("rlinf")
pytest.importorskip("ray")


@pytest.mark.parametrize("provided", [1, 2, 3, 4, 5, 6])
def test_partial_cli_contract_rejected_before_preparation(provided):
    from tools.ci import pi05_maniskill_stage1 as stage1

    names = ("autotune_contract", "autotune_contract_sha256", "autotune_cache_root")
    args = Namespace(**{name: "value" for i, name in enumerate(names) if provided & (1 << i)})
    with pytest.raises(ValueError, match="must be supplied together"):
        stage1.prepare(args)


def test_actual_parser_exposes_explicit_trio(monkeypatch, tmp_path):
    from tools.ci import pi05_maniskill_stage1 as stage1

    received = []
    monkeypatch.setattr(stage1, "prepare", lambda args: (received.append(args), {}))
    argv = [
        "stage1",
        "--dry-run",
        "--provenance-sha256",
        "fixture",
        "--autotune-contract",
        str(tmp_path / "contract.json"),
        "--autotune-contract-sha256",
        "a" * 64,
        "--autotune-cache-root",
        str(tmp_path / "cache"),
    ]
    for name in ("upstream-root", "config", "checkpoint", "reference-dir", "provenance", "output"):
        argv.extend(("--" + name, str(tmp_path / name)))
    monkeypatch.setattr(sys, "argv", argv)
    stage1.main()
    assert received[0].autotune_contract == tmp_path / "contract.json"
    assert received[0].autotune_contract_sha256 == "a" * 64
    assert received[0].autotune_cache_root == tmp_path / "cache"


@pytest.mark.parametrize("tampered", [False, True])
@pytest.mark.parametrize("strict_config", [False, True])
def test_prepare_binds_real_contract_without_creating_cache(tmp_path, monkeypatch, tampered, strict_config):
    import torch
    from torch._inductor.codecache import code_hash
    from tools.ci import inductor_autotune_contract as compiler
    from tools.ci import pi05_maniskill_stage1 as stage1
    from tools.ci.test_fsdp_reference_reduction import _prepare_fixture

    args = _prepare_fixture(tmp_path, monkeypatch)
    if strict_config:
        import rlinf.config

        def lock_config(cfg):
            OmegaConf.set_struct(cfg, True)
            return cfg

        monkeypatch.setattr(rlinf.config, "validate_cfg", lock_config)
    source = "# Metadata fixture; never executed."
    contract = {
        "schema": compiler.SCHEMA,
        "world_size": 1,
        "software": compiler.software_identity(),
        "ranks": [
            {
                "rank": 0,
                "backend_hash": "a" * 64,
                "device": {
                    "type": "cuda",
                    "index": 0,
                    "multi_processor_count": 132,
                    "cc": 90,
                    "major": 9,
                    "regs_per_multiprocessor": 65536,
                    "max_threads_per_multi_processor": 2048,
                    "warp_size": 32,
                },
                "kernels": [
                    {
                        "filename": code_hash(source) + ".py",
                        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                        "kernel_name": "triton_test",
                        "configs_hash": "b" * 64,
                        "selected_config": {"XBLOCK": 32, "num_warps": 4, "num_stages": 1},
                    }
                ],
            }
        ],
    }
    args.autotune_contract = tmp_path / "compiler-contract.json"
    args.autotune_contract.write_text(json.dumps(contract))
    args.autotune_contract_sha256 = stage1.file_sha256(args.autotune_contract)
    args.autotune_cache_root = tmp_path / "node-local-cache"
    original = args.config.read_bytes()
    if tampered:
        args.autotune_contract.write_text(json.dumps(contract) + " ")
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            stage1.prepare(args)
        assert not args.output.exists()
    else:
        cfg, receipt = stage1.prepare(args)
        if strict_config:
            assert OmegaConf.is_struct(cfg.enactive_sft) is True
            with pytest.raises(AttributeError):
                cfg.enactive_sft.unexpected_field = True
        assert cfg.enactive_sft.autotune_contract_sha256 == args.autotune_contract_sha256
        assert cfg.enactive_sft.autotune_cache_root == str(args.autotune_cache_root)
        assert receipt["compiler_autotune"]["checkpoint_contract"]["manifest_sha256"] == args.autotune_contract_sha256
        assert OmegaConf.load(args.output / "resolved.yaml").enactive_sft == cfg.enactive_sft
    assert args.config.read_bytes() == original
    assert not args.autotune_cache_root.exists() and not torch.cuda.is_initialized()


@pytest.mark.parametrize("enabled,rejected", [(False, False), (True, False), (True, True)])
def test_cache_admission_precedes_model_construction(monkeypatch, tmp_path, enabled, rejected):
    from enactive.training.rl.policies import sft_matched
    from tools.ci import inductor_autotune_contract as compiler
    from tools.ci import pi05_maniskill_stage1 as stage1

    worker = object.__new__(stage1.EnactiveVlaSftWorker)
    worker._rank, worker._world_size = 3, 4
    settings = {"output": str(tmp_path), "checkpoint": "unused", "reference_dir": "unused"}
    if enabled:
        settings.update(
            autotune_contract=str(tmp_path / "contract.json"),
            autotune_contract_sha256="a" * 64,
            autotune_cache_root=str(tmp_path / "node-local"),
        )
    worker.cfg = OmegaConf.create(
        {
            "enactive_sft": settings,
            "actor": {
                "model": {
                    "openpi": {
                        "rlt_" + key: 1
                        for key in ("input_dim", "embed_dim", "prefix_seq_len", "num_layers", "num_heads", "mlp_ratio")
                    }
                }
            },
        }
    )
    events = []

    def seed(**kwargs):
        events.append("seed")
        assert kwargs["rank"] == 3 and kwargs["world_size"] == 4
        assert kwargs["cache_root"] == tmp_path / "node-local"
        if rejected:
            raise ValueError("compiler identity differs")
        return {"checkpoint_contract": {"manifest_sha256": "a" * 64}}

    class ConstructionReached(Exception):
        pass

    def construct(*args, **kwargs):
        events.append("model")
        raise ConstructionReached

    monkeypatch.setattr(compiler, "seed_rank", seed)
    monkeypatch.setattr(sft_matched, "load_matched_stage1_model", construct)
    with pytest.raises(ValueError if rejected else ConstructionReached):
        worker.model_provider_func()
    assert events == (["seed"] if rejected else (["seed", "model"] if enabled else ["model"]))
    receipt = tmp_path / "autotune-rank-3.json"
    assert receipt.exists() == (enabled and not rejected)
    if receipt.exists():
        assert json.loads(receipt.read_text()) == worker._autotune_contract_receipt


@pytest.mark.parametrize("changed", [None, "manifest_sha256", "world_size", "software_identity_sha256"])
def test_resume_binds_portable_identity_before_native_io(tmp_path, monkeypatch, changed):
    from tools.ci import pi05_maniskill_stage1 as stage1

    worker = object.__new__(stage1.EnactiveVlaSftWorker)
    worker._rank, worker._world_size = 0, 4
    worker.model = SimpleNamespace(module=SimpleNamespace())
    worker.cfg = OmegaConf.create(
        {
            "enactive_sft": {
                "autotune_contract": str(tmp_path / "contract.json"),
                "autotune_cache_root": "/new/node-local-cache",
            }
        }
    )
    stable = {
        "schema": "enactive.inductor-autotune-resume.v1",
        "manifest_sha256": "a" * 64,
        "world_size": 4,
        "software_identity_sha256": "b" * 64,
    }
    worker._autotune_contract_receipt = {"checkpoint_contract": stable, "cache_root": "/old/cache"}
    saved = worker._fsdp_wrap_contract()
    assert "cache" not in json.dumps(saved)
    if changed:
        saved["compiler_autotune"][changed] = 8 if changed == "world_size" else "c" * 64
    (tmp_path / "enactive-fsdp-wrap.json").write_text(json.dumps(saved))
    restored = []
    monkeypatch.setattr(stage1.FSDPVlaSftWorker, "load_checkpoint", lambda self, path: restored.append(Path(path)))
    if changed:
        with pytest.raises(ValueError, match="same FSDP wrap contract"):
            worker.load_checkpoint(str(tmp_path))
        assert restored == []
    else:
        worker.load_checkpoint(str(tmp_path))
        assert restored == [tmp_path]
