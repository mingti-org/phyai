"""Portable contract rejection and real Torch cache lookup, without CUDA execution."""

from copy import deepcopy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

import pytest
import torch
from torch._inductor.codecache import code_hash
from torch._inductor.runtime.autotune_cache import AutotuneCache
from torch._inductor.runtime.triton_heuristics import hash_configs
from triton import Config

from tools.ci import inductor_autotune_contract as owner


DEVICE = {
    "type": "cuda",
    "index": 0,
    "multi_processor_count": 132,
    "cc": 90,
    "major": 9,
    "regs_per_multiprocessor": 65536,
    "max_threads_per_multi_processor": 2048,
    "warp_size": 32,
}
BACKEND = "b" * 64
CONFIGS = [Config({"XBLOCK": 8}, num_warps=2, num_stages=1), Config({"XBLOCK": 32}, num_warps=4, num_stages=1)]


def write_contract(path: Path, value: dict) -> str:
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def case(tmp_path, monkeypatch):
    source = "# Test metadata only; this file is never executed."
    kernel = {
        "filename": code_hash(source) + ".py",
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "kernel_name": "triton_test_reduction",
        "configs_hash": hash_configs(CONFIGS),
        "selected_config": {"XBLOCK": 32, "num_warps": 4, "num_stages": 1},
    }
    contract = {
        "schema": owner.SCHEMA,
        "world_size": 2,
        "software": owner.software_identity(),
        "ranks": [
            {"rank": rank, "device": dict(DEVICE), "backend_hash": BACKEND, "kernels": [deepcopy(kernel)]}
            for rank in range(2)
        ],
    }
    path = tmp_path / "contract.json"
    sha = write_contract(path, contract)
    monkeypatch.setattr(owner, "_runtime_device", lambda: (dict(DEVICE), BACKEND))
    # Restore process environment after the opt-in operation under test.
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "prior-inductor"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "prior-triton"))
    assert not torch.cuda.is_initialized()
    yield path, sha, tmp_path / "private-cache", contract
    assert not torch.cuda.is_initialized()


def test_prepare_is_read_only_and_node_independent(case):
    path, sha, root, _ = case
    before = dict(os.environ)
    result = owner.prepare_contract(path, sha, root)
    assert result["cpu_only"] and not result["runtime_device_backend_validated"]
    assert not root.exists() and dict(os.environ) == before
    # A remote node may have its own independent directory at this absolute path.
    root.mkdir()
    assert owner.prepare_contract(path, sha, root)["checkpoint_contract"] == result["checkpoint_contract"]


def test_real_torch_cache_selects_config_without_python_or_binary(case):
    path, sha, root, contract = case
    receipt = owner.seed_rank(path, sha, root, 0, 2)
    kernel = contract["ranks"][0]["kernels"][0]
    generated = Path(receipt["inductor_cache"]) / kernel["filename"][1:3] / kernel["filename"]
    meta = {
        "autotune_local_cache": True,
        "autotune_remote_cache": False,
        "coordinate_descent_tuning": False,
        "is_fbcode": False,
    }
    actual = AutotuneCache.create(meta, str(generated), hash_configs(CONFIGS))
    assert actual.read_best(meta, CONFIGS) is CONFIGS[1]
    assert not generated.exists() and not list(Path(receipt["triton_cache"]).iterdir())
    assert [p.suffix for p in Path(receipt["inductor_cache"]).rglob("*") if p.is_file()] == [".best_config"]
    stored = json.loads(Path(receipt["kernels"][0]["cache_file"]).read_text())
    assert "time_taken_ms" not in stored and "triton_cache_hash" not in stored
    different_configs = AutotuneCache.create(meta, str(generated), "f" * 64)
    assert different_configs.read_best(meta, CONFIGS) is None
    assert not receipt["actual_candidate_launch_selection_proven"]
    other = owner.seed_rank(path, sha, root, 1, 2)
    assert other["checkpoint_contract"] == receipt["checkpoint_contract"]
    assert other["inductor_cache"] != receipt["inductor_cache"]


@pytest.mark.parametrize(
    "mode",
    [
        "digest",
        "software",
        "device",
        "backend",
        "world_size",
        "rank",
        "filename",
        "duplicate_rank",
        "duplicate_kernel",
        "absolute_module",
        "extra_path",
        "config",
        "relative_root",
        "parent_root",
        "symlink_root",
    ],
)
def test_invalid_contracts_fail_before_cache_or_environment_changes(case, mode):
    path, sha, root, contract = case
    rank, world_size = 0, 2
    if mode == "digest":
        path.write_text(path.read_text() + " ")
    elif mode == "software":
        contract["software"]["torch"] = "different"
    elif mode == "device":
        contract["ranks"][0]["device"]["multi_processor_count"] = 1
    elif mode == "backend":
        contract["ranks"][0]["backend_hash"] = "a" * 64
    elif mode == "world_size":
        world_size = 1
    elif mode == "rank":
        rank = 2
    elif mode == "filename":
        contract["ranks"][0]["kernels"][0]["filename"] = "../../outside.py"
    elif mode == "duplicate_rank":
        contract["ranks"][1]["rank"] = 0
    elif mode == "duplicate_kernel":
        contract["ranks"][0]["kernels"] *= 2
    elif mode == "absolute_module":
        sources = contract["software"]["runtime_source_sha256"]
        value = sources.pop(next(iter(sources)))
        sources["/installation/runtime.py"] = value
    elif mode == "extra_path":
        contract["ranks"][0]["kernels"][0]["source_path"] = "/reference/source.py"
    elif mode == "config":
        contract["ranks"][0]["kernels"][0]["selected_config"]["found_by_coordesc"] = True
    elif mode == "relative_root":
        root = Path("relative-cache")
    elif mode == "parent_root":
        root = root.parent / ".." / "escape"
    elif mode == "symlink_root":
        destination = root.parent / "actual-cache"
        destination.mkdir()
        root.symlink_to(destination, target_is_directory=True)
    if mode != "digest":
        sha = write_contract(path, contract)
    before = dict(os.environ)
    with pytest.raises(ValueError):
        owner.seed_rank(path, sha, root, rank, world_size)
    assert dict(os.environ) == before
    assert not (root / "rank-0").exists()


def test_reused_rank_and_foreign_owner_are_rejected_without_overwrite(case):
    path, sha, root, contract = case
    first = owner.seed_rank(path, sha, root, 0, 2)
    cache_file = Path(first["kernels"][0]["cache_file"])
    data = cache_file.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        owner.seed_rank(path, sha, root, 0, 2)
    contract["ranks"][1]["kernels"][0]["selected_config"]["XBLOCK"] = 8
    changed = write_contract(path, contract)
    with pytest.raises(ValueError, match="another contract"):
        owner.seed_rank(path, changed, root, 1, 2)
    assert cache_file.read_bytes() == data and not (root / "rank-1").exists()


def test_unowned_root_with_existing_files_is_rejected(case):
    path, sha, root, _ = case
    root.mkdir()
    foreign = root / "reference.cache"
    foreign.write_bytes(b"must remain untouched")
    with pytest.raises(ValueError, match="foreign entries"):
        owner.seed_rank(path, sha, root, 0, 2)
    assert foreign.read_bytes() == b"must remain untouched"
    assert list(root.iterdir()) == [foreign]


def _seed_child(path, sha, root, rank, queue):
    result = owner.seed_rank(path, sha, root, rank, 2)
    queue.put(result["checkpoint_contract"])


def test_two_processes_reserve_separate_rank_caches(case):
    path, sha, root, _ = case
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    processes = [context.Process(target=_seed_child, args=(path, sha, root, rank, queue)) for rank in range(2)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    assert queue.get(timeout=2) == queue.get(timeout=2)
    assert all((root / f"rank-{rank}/seed-receipt.json").is_file() for rank in range(2))


def test_export_actual_rank_events_is_portable_and_rejects_conflicts(case):
    _, _, _, contract = case
    captured = {"software": contract["software"], "ranks": []}
    for rank in contract["ranks"]:
        kernel = rank["kernels"][0]
        event = {
            **kernel,
            "source_filename": kernel["filename"],
            "rank": rank["rank"],
            "device": rank["device"],
            "backend_hash": rank["backend_hash"],
            "backward_completed": True,
            "source_path": "/unavailable/reference.py",
        }
        captured["ranks"].append({"rank": rank["rank"], "events": [event, deepcopy(event)]})
    assert owner.export_contract(captured) == contract
    captured["ranks"][0]["events"][1]["selected_config"]["XBLOCK"] = 8
    with pytest.raises(ValueError, match="Conflicting"):
        owner.export_contract(captured)


def test_export_single_process_experiment_drops_all_source_paths(case):
    _, _, _, contract = case
    rank = contract["ranks"][0]
    kernel = rank["kernels"][0]
    old = {
        "schema": "candidate-inductor-config.v1",
        "software": deepcopy(contract["software"]),
        "kernel": {**kernel, "device": rank["device"], "backend_hash": rank["backend_hash"]},
        "configs_hash": kernel["configs_hash"],
        "selected_config": kernel["selected_config"],
        "source_sha256": {"/missing/reference.py": "f" * 64},
    }
    old["software"]["runtime_source_sha256"] = {
        "/different/install/" + k.replace(".", "/") + ".py": v
        for k, v in old["software"]["runtime_source_sha256"].items()
    }
    result = owner.export_contract(old)
    assert result["world_size"] == 1 and result["ranks"] == [rank]
    assert "/" not in json.dumps(result)


def test_duplicate_json_keys_are_rejected(case):
    path, _, root, _ = case
    raw = path.read_bytes().replace(b'"world_size": 2', b'"world_size": 2, "world_size": 2')
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        owner.prepare_contract(path, hashlib.sha256(raw).hexdigest(), root)
